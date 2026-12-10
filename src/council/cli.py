"""council: ask several models, make them check each other, get one answer.

    council "question"  -m anthropic:claude-sonnet-4-5 -m openai:gpt-4.1 -m gemini:gemini-2.5-pro
    council "question"  --preset frontier --judge anthropic:claude-opus-4-5 --rounds 2 -o debate.md
    echo "question" | council -  --preset local          # all Ollama models
    council --demo                                        # offline demo with scripted members
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__
from .debate import Council, Session
from .providers import ProviderError

PRESETS = {
    "frontier": ["anthropic:claude-sonnet-4-5", "openai:gpt-4.1", "gemini:gemini-2.5-pro"],
    "fast": ["anthropic:claude-haiku-4-5", "openai:gpt-4.1-mini", "gemini:gemini-2.5-flash"],
    "local": ["ollama:llama3.2", "ollama:qwen2.5", "ollama:mistral"],
}


def to_markdown(s: Session) -> str:
    v = s.verdict
    out = [f"# Council\n\n**Question.** {s.question}\n"]
    if v:
        out.append(f"## Verdict\n\n**{v.answer or '(no answer)'}**\n\nConfidence {v.confidence:.0%}. {v.reasoning}\n")
        if v.supported_by:
            out.append(f"Supported by: {', '.join(v.supported_by)}.\n")
        if v.dissent:
            out.append(f"**Dissent.** {v.dissent}\n")
    out.append(f"Agreement between members: {s.agreement_before:.0%} before cross-examination, {s.agreement_after:.0%} after.\n")
    out.append("## Members\n\n" + "\n".join(f"- **{letter}**: `{m}`" for m, letter in sorted(s.letters.items(), key=lambda kv: kv[1])) + "\n")
    stage_names = {"answer": "Independent answers", "cross": "Cross-examination", "verify": "Verifier", "skeptic": "Skeptic", "judge": "Judge"}
    last = None
    for t in s.turns:
        name = stage_names.get(t.stage, t.stage.replace("cross", "Cross-examination, round "))
        if name != last:
            out.append(f"## {name}\n")
            last = name
        who = t.letter if len(t.letter) == 1 else t.letter.title()
        body = f"_error: {t.error}_" if t.error else t.text.strip()
        out.append(f"### {who} · `{t.member}`\n\n{body}\n")
    out.append(f"---\n{s.tokens:,} tokens.\n")
    return "\n".join(out)


def to_json(s: Session) -> str:
    return json.dumps({
        "question": s.question, "members": s.letters,
        "verdict": s.verdict.__dict__ if s.verdict else None,
        "agreement_before": s.agreement_before, "agreement_after": s.agreement_after, "tokens": s.tokens,
        "turns": [t.__dict__ for t in s.turns],
    }, indent=2)


def _progress(t) -> None:
    if not sys.stderr.isatty():
        return
    mark = "x" if t.error else "."
    sys.stderr.write(f"  {t.stage:<8} {t.letter:<9} {t.member:<36} {mark} {t.latency_ms / 1000:5.1f}s\n")


def _safe_console() -> None:
    """Windows consoles and CI pipes may not be UTF-8; never crash on a symbol."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and (stream.encoding or "").lower().replace("-", "") != "utf8":
            stream.reconfigure(errors="replace")


def main(argv: list[str] | None = None) -> int:
    _safe_console()
    p = argparse.ArgumentParser(prog="council", description="Multi-model debate with an independent judge")
    p.add_argument("question", nargs="?", help="the question, or - to read stdin")
    p.add_argument("-m", "--member", action="append", default=[], help="provider:model (repeatable)")
    p.add_argument("--preset", choices=sorted(PRESETS))
    p.add_argument("--judge", help="provider:model for the judge (default: first member)")
    p.add_argument("--skeptic", help="provider:model for a skeptic pass")
    p.add_argument("--verifier", help="provider:model for a fact/number verifier pass")
    p.add_argument("--rounds", type=int, default=1, help="cross-examination rounds (0 = vote only)")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--seed", type=int)
    p.add_argument("-o", "--out", help="write the transcript (.md or .json)")
    p.add_argument("--json", action="store_true", help="print JSON instead of the verdict")
    p.add_argument("--demo", action="store_true", help="run offline with scripted members")
    p.add_argument("--version", action="version", version=f"council {__version__}")
    a = p.parse_args(argv)

    if a.demo:
        from .demo import install

        install()
        a.question = a.question or "A bat and a ball cost $1.10 together. The bat costs $1.00 more than the ball. How much is the ball?"
        a.member = ["demo:fast-thinker", "demo:careful", "demo:contrarian"]
        a.judge, a.skeptic, a.verifier = "demo:judge", "demo:skeptic", "demo:verifier"
    if a.question == "-" or (a.question is None and not sys.stdin.isatty()):
        a.question = sys.stdin.read().strip()
    if not a.question:
        p.error("give a question (or - for stdin)")
    members = a.member + (PRESETS[a.preset] if a.preset else [])
    if len(members) < 2:
        p.error("need at least two members: use -m twice or --preset")
    c = Council(members, a.judge or members[0], a.skeptic, a.verifier, a.rounds, a.temperature, seed=a.seed, on_turn=_progress)
    try:
        s = c.run(a.question)
    except ProviderError as e:
        print(f"council: {e}", file=sys.stderr)
        return 2
    if a.out:
        Path(a.out).write_text(to_json(s) if a.out.endswith(".json") else to_markdown(s), encoding="utf-8")
    if a.json:
        print(to_json(s))
    else:
        v = s.verdict
        bold = (lambda x: f"\033[1m{x}\033[0m") if sys.stdout.isatty() and not os.environ.get("NO_COLOR") else (lambda x: x)
        print(bold(v.answer or "(no verdict)"))
        print(f"\nconfidence {v.confidence:.0%} · agreement {s.agreement_before:.0%} → {s.agreement_after:.0%} · {s.tokens:,} tokens")
        if v.reasoning:
            print(f"\n{v.reasoning}")
        if v.dissent:
            print(f"\ndissent: {v.dissent}")
        if a.out:
            print(f"\ntranscript: {a.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
