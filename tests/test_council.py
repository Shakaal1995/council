import io
import json
import threading

import pytest

from council import providers
from council.cli import main, to_markdown
from council.debate import Council, agreement, extract_answer, parse_verdict
from council.providers import Completion, ProviderError, Request

CALLS: list[tuple[str, Request]] = []
LOCK = threading.Lock()


def fake(name: str, r: Request) -> Completion:
    with LOCK:
        CALLS.append((name, r))
    if name == "broken":
        raise ProviderError("boom")
    if name == "judge":
        return Completion('Here: {"answer": "42", "confidence": 1.7, "reasoning": "r", "supported_by": ["a"], "dissent": ""}', "fake", name, 5, 5)
    if name.startswith("wrong") and "Other answers" not in r.prompt:
        return Completion("I think 41.\nANSWER: 41", "fake", name, 3, 3)
    return Completion("Work.\nANSWER: 42", "fake", name, 3, 3)


@pytest.fixture(autouse=True)
def fake_provider(monkeypatch):
    CALLS.clear()
    monkeypatch.setitem(providers.PROVIDERS, "fake", fake)


def prompts_of(stage_marker: str) -> list[tuple[str, str]]:
    return [(n, r.prompt) for n, r in CALLS if stage_marker in r.system]


def test_full_protocol():
    s = Council(["fake:a", "fake:wrong-b", "fake:c"], "fake:judge", skeptic="fake:s", verifier="fake:v", seed=1).run("Q?")
    stages = [t.stage for t in s.turns]
    assert stages.count("answer") == 3 and stages.count("cross") == 3
    assert stages[-3:] == ["verify", "skeptic", "judge"]
    assert s.agreement_before == pytest.approx(1 / 3, abs=1e-3) and s.agreement_after == 1.0
    assert s.verdict.answer == "42" and s.verdict.confidence == 1.0  # clamped
    assert s.verdict.supported_by == ["A"]
    assert s.tokens > 0


def test_first_round_is_blind():
    Council(["fake:a", "fake:b"], "fake:judge").run("What is 6*7?")
    for _, p in prompts_of("independently"):
        assert p == "What is 6*7?"


def test_cross_examination_is_anonymous_and_excludes_self():
    s = Council(["fake:alpha-model", "fake:beta-model", "fake:gamma-model"], "fake:judge", seed=7).run("Q?")
    for name, p in prompts_of("Check each one"):
        assert "fake:" not in p and "alpha-model" not in p and "beta-model" not in p
        me = s.letters[f"fake:{name}"]
        others = sorted(v for k, v in s.letters.items() if k != f"fake:{name}")
        assert f"(you are {me})" in p
        assert sorted(x.split("\n")[0] for x in p.split("### Answer ")[1:]) == others
    jp = prompts_of("judge of a panel")[0][1]
    assert "fake:" not in jp


def test_seed_makes_letters_reproducible():
    a = Council(["fake:a", "fake:b", "fake:c"], "fake:judge", seed=42).run("Q").letters
    b = Council(["fake:a", "fake:b", "fake:c"], "fake:judge", seed=42).run("Q").letters
    assert a == b


def test_failed_member_is_tolerated_but_two_are_needed():
    s = Council(["fake:a", "fake:broken", "fake:c"], "fake:judge").run("Q")
    assert any(t.error for t in s.turns)
    assert s.verdict.answer == "42"
    with pytest.raises(ProviderError, match="fewer than two"):
        Council(["fake:a", "fake:broken"], "fake:judge").run("Q")


def test_zero_rounds_skips_cross():
    s = Council(["fake:a", "fake:b"], "fake:judge", rounds=0).run("Q")
    assert [t.stage for t in s.turns] == ["answer", "answer", "judge"]


def test_two_rounds():
    s = Council(["fake:a", "fake:b"], "fake:judge", rounds=2).run("Q")
    assert [t.stage for t in s.turns].count("cross2") == 2


def test_needs_two_members():
    with pytest.raises(ValueError):
        Council(["fake:a"], "fake:judge")


@pytest.mark.parametrize("text,ans", [
    ("blah\nANSWER: $0.05", "$0.05"),
    ("**Answer:** Paris", "Paris"),
    ("ANSWER: 1\nmore\nANSWER: 2", "2"),
    ("no marker here\nlast line", "last line"),
    ("", ""),
])
def test_extract_answer(text, ans):
    assert extract_answer(text) == ans


def test_agreement():
    assert agreement(["$0.05", "0.05", "$0.05."]) == 1.0
    assert agreement(["Paris", "London"]) == 0.0
    assert agreement(["x"]) == 1.0
    assert agreement(["Yes", "yes, because the premise holds"]) == 1.0


def test_parse_verdict_fallback():
    v = parse_verdict("I think the answer is Paris.\nANSWER: Paris")
    assert not v.parsed and v.answer == "Paris"
    v = parse_verdict('```json\n{"answer": "Lyon", "confidence": "0.4"}\n```')
    assert v.parsed and v.answer == "Lyon" and v.confidence == 0.4


def test_markdown_transcript_shape():
    s = Council(["fake:a", "fake:b"], "fake:judge", skeptic="fake:s").run("Q?")
    md = to_markdown(s)
    for h in ("## Verdict", "## Independent answers", "## Cross-examination", "## Skeptic", "## Judge", "## Members"):
        assert h in md


def test_cli_demo_and_outputs(tmp_path, capsys):
    assert main(["--demo", "--seed", "1"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("$0.05") and "33% → 100%" in out
    j = tmp_path / "d.json"
    assert main(["--demo", "-o", str(j)]) == 0
    d = json.loads(j.read_text())
    assert d["verdict"]["answer"] == "$0.05" and len(d["turns"]) == 9
    capsys.readouterr()
    assert main(["--demo", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["agreement_after"] == 1.0


def test_cli_stdin_and_validation(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO("What is 6*7?\n"))
    assert main(["-", "-m", "fake:a", "-m", "fake:b", "--judge", "fake:judge"]) == 0
    assert capsys.readouterr().out.startswith("42")
    with pytest.raises(SystemExit):
        main(["Q", "-m", "fake:a"])


def test_cli_provider_failure_exit_code(capsys):
    assert main(["Q", "-m", "fake:broken", "-m", "fake:broken", "--judge", "fake:judge"]) == 2
