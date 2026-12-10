"""The council protocol.

1. Independent answers. Every member answers alone, in parallel, without
   seeing anyone else. This is where the diversity comes from: if they talk
   first they converge on whoever spoke first.
2. Cross-examination (N rounds). Each member sees the other answers under
   shuffled letters, never model names, so nobody defers to a brand. It
   then lists concrete errors and gives a revised answer. Members are told
   to change their answer only for a reason, not because others disagree.
3. Skeptic and verifier passes (optional roles). One model hunts for the
   strongest objection to the leading answer; another checks every number,
   calculation and checkable fact.
4. Judge. Sees everything (still anonymised), weighs arguments rather than
   votes, and returns JSON: final answer, confidence, which positions
   survived, and the dissent that should be shown to the user.

Agreement between members is measured before and after cross-examination,
so you can see whether the council converged or just argued.
"""

from __future__ import annotations

import json
import random
import re
import string
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from .providers import Completion, ProviderError, Request, complete

ANSWER_SYS = (
    "You are one member of a panel answering a hard question independently. Think it through, "
    "show the key steps briefly, and end with a line starting with 'ANSWER:' that states your final answer plainly."
)

CROSS_SYS = (
    "You are on a panel. Below are anonymous answers from other panelists, plus your own previous answer. "
    "Check each one for concrete errors: wrong facts, arithmetic, logic gaps, unstated assumptions. "
    "Change your answer only if you find a specific reason; disagreement alone is not a reason. "
    "Reply with: CRITIQUE: (bullet points naming answers by letter), then your revised reasoning, "
    "then a final line starting with 'ANSWER:'."
)

SKEPTIC_SYS = (
    "You are the panel's skeptic. Find the single strongest objection to the answer that currently looks most "
    "likely to win, and any case where the question is ambiguous. If you genuinely find nothing, say so. "
    "Be specific. End with 'VERDICT: holds' or 'VERDICT: broken'."
)

VERIFIER_SYS = (
    "You are the panel's verifier. Recompute every number and check every verifiable claim in the answers below. "
    "List each check as 'OK:' or 'WRONG:' with the correct value. Do not offer opinions."
)

JUDGE_SYS = (
    "You are the judge of a panel. Decide the best final answer from the arguments, not from how many panelists "
    "agree: a single correct minority answer beats a wrong majority. Return ONLY a JSON object with keys: "
    '"answer" (string, the final answer), "confidence" (number 0-1), "reasoning" (2-4 sentences), '
    '"supported_by" (list of letters whose final answers match), "dissent" (string, the strongest remaining '
    'disagreement or "" if none).'
)


@dataclass
class Turn:
    stage: str
    member: str  # provider spec
    letter: str
    text: str
    answer: str = ""
    tokens: int = 0
    latency_ms: float = 0.0
    error: str | None = None


@dataclass
class Verdict:
    answer: str
    confidence: float
    reasoning: str
    supported_by: list[str]
    dissent: str
    raw: str = ""
    parsed: bool = True


@dataclass
class Session:
    question: str
    members: list[str]
    letters: dict[str, str]  # member -> letter (stable for the whole session)
    turns: list[Turn] = field(default_factory=list)
    verdict: Verdict | None = None
    agreement_before: float = 0.0
    agreement_after: float = 0.0

    @property
    def tokens(self) -> int:
        return sum(t.tokens for t in self.turns)

    def latest(self, member: str) -> Turn | None:
        for t in reversed(self.turns):
            if t.member == member and t.stage in ("answer", "cross") and not t.error:
                return t
        return None


_ANSWER = re.compile(r"^\s*\**ANSWER\**\s*[:：]\s*(.+)$", re.I | re.M)


def extract_answer(text: str) -> str:
    m = list(_ANSWER.finditer(text))
    if m:
        return m[-1].group(1).strip().strip("*").strip()
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1][:300] if lines else ""


def _norm(a: str) -> str:
    return re.sub(r"[^a-z0-9.%-]+", " ", a.lower()).strip()


def agreement(answers: list[str]) -> float:
    """Share of member pairs whose final answers match after normalisation
    (exact, or one contains the other for short answers)."""
    a = [_norm(x) for x in answers if x]
    if len(a) < 2:
        return 1.0
    pairs = same = 0
    for i in range(len(a)):
        for j in range(i + 1, len(a)):
            pairs += 1
            x, y = a[i], a[j]
            if x == y or (min(len(x), len(y)) <= 40 and (x in y or y in x) and min(len(x), len(y)) > 0):
                same += 1
    return round(same / pairs, 3)


def parse_verdict(text: str) -> Verdict:
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            return Verdict(
                answer=str(d.get("answer", "")).strip(),
                confidence=max(0.0, min(1.0, float(d.get("confidence", 0.5)))),
                reasoning=str(d.get("reasoning", "")).strip(),
                supported_by=[str(x).strip().upper() for x in d.get("supported_by") or []],
                dissent=str(d.get("dissent", "") or "").strip(),
                raw=text,
            )
        except (ValueError, TypeError):
            pass
    return Verdict(extract_answer(text), 0.5, text.strip()[:600], [], "", raw=text, parsed=False)


class Council:
    def __init__(self, members: list[str], judge: str, skeptic: str | None = None, verifier: str | None = None,
                 rounds: int = 1, temperature: float = 0.7, max_tokens: int = 1500, seed: int | None = None,
                 on_turn=None):
        if len(members) < 2:
            raise ValueError("a council needs at least two members")
        self.members, self.judge, self.skeptic, self.verifier = members, judge, skeptic, verifier
        self.rounds, self.temperature, self.max_tokens = rounds, temperature, max_tokens
        self.rng = random.Random(seed)
        self.on_turn = on_turn or (lambda t: None)

    def _ask(self, stage: str, member: str, letter: str, system: str, prompt: str, temperature: float) -> Turn:
        try:
            c: Completion = complete(member, Request(prompt, system, temperature, self.max_tokens))
            t = Turn(stage, member, letter, c.text, extract_answer(c.text), c.input_tokens + c.output_tokens, c.latency_ms)
        except ProviderError as e:
            t = Turn(stage, member, letter, "", error=str(e))
        self.on_turn(t)
        return t

    def _others_block(self, s: Session, me: str | None) -> str:
        items = [(s.letters[m], s.latest(m)) for m in s.members if m != me]
        items = [(letter, t) for letter, t in items if t]
        self.rng.shuffle(items)
        return "\n\n".join(f"### Answer {letter}\n{t.text.strip()}" for letter, t in items)

    def run(self, question: str) -> Session:
        letters = list(string.ascii_uppercase[: len(self.members)])
        self.rng.shuffle(letters)
        s = Session(question, list(self.members), dict(zip(self.members, letters, strict=True)))

        with ThreadPoolExecutor(max_workers=len(self.members)) as ex:
            first = list(ex.map(lambda m: self._ask("answer", m, s.letters[m], ANSWER_SYS, question, self.temperature), self.members))
        s.turns += first
        live = [m for m in self.members if s.latest(m)]
        if len(live) < 2:
            raise ProviderError("fewer than two members answered: " + "; ".join(t.error or "" for t in first if t.error))
        s.agreement_before = agreement([s.latest(m).answer for m in live])

        for r in range(self.rounds):
            def cross(m: str, r: int = r) -> Turn:
                mine = s.latest(m)
                prompt = (f"Question:\n{question}\n\nYour previous answer (you are {s.letters[m]}):\n{mine.text.strip()}\n\n"
                          f"Other answers:\n\n{self._others_block(s, m)}")
                return self._ask("cross" if r == 0 else f"cross{r + 1}", m, s.letters[m], CROSS_SYS, prompt, max(0.2, self.temperature / 2))
            with ThreadPoolExecutor(max_workers=len(live)) as ex:
                s.turns += list(ex.map(cross, live))
        s.agreement_after = agreement([s.latest(m).answer for m in live])

        panel = self._others_block(s, None)
        if self.verifier:
            s.turns.append(self._ask("verify", self.verifier, "verifier", VERIFIER_SYS, f"Question:\n{question}\n\n{panel}", 0.0))
        if self.skeptic:
            s.turns.append(self._ask("skeptic", self.skeptic, "skeptic", SKEPTIC_SYS, f"Question:\n{question}\n\n{panel}", 0.3))

        extras = "".join(f"\n\n### {t.stage.title()} notes\n{t.text.strip()}" for t in s.turns if t.stage in ("verify", "skeptic") and not t.error)
        jt = self._ask("judge", self.judge, "judge", JUDGE_SYS, f"Question:\n{question}\n\nFinal panel answers:\n\n{panel}{extras}", 0.0)
        s.turns.append(jt)
        s.verdict = parse_verdict(jt.text) if not jt.error else Verdict("", 0.0, f"judge failed: {jt.error}", [], "", parsed=False)
        return s
