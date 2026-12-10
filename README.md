# council

[![CI](https://github.com/Shakaal1995/council/actions/workflows/ci.yml/badge.svg)](https://github.com/Shakaal1995/council/actions/workflows/ci.yml)

Ask a hard question to several models at once, make them check each other's work, and get one answer with a confidence level and the remaining disagreement spelled out.

```text
$ council --demo
$0.05

confidence 97% · agreement 33% → 100% · 967 tokens

Setting ball = x gives x + (x + 1.00) = 1.10, so x = 0.05. The initial $0.10 answer fails the total
check (1.20), and its author corrected it under cross-examination.

dissent: One member initially flagged ambiguity in "costs $1.00 more"; read literally there is none.
```

`--demo` runs offline with scripted members, so you can see the protocol without an API key. With real models:

```bash
council "Is it safe to run VACUUM FULL on a 400 GB Postgres table during business hours?" \
  -m anthropic:claude-sonnet-4-5 -m openai:gpt-4.1 -m gemini:gemini-2.5-pro \
  --verifier openai:gpt-4.1-mini --skeptic gemini:gemini-2.5-flash \
  --judge anthropic:claude-opus-4-5 -o debate.md
```

## Why a protocol and not just "ask three models"

Asking several models and taking a majority vote helps a little. Letting them read each other's answers usually helps more, but only if you avoid the ways group discussion goes wrong. council is built around those:

1. **Blind first answers.** Every member answers alone and in parallel. If they see each other first, they anchor on whoever went first, and you lose the independent errors that make an ensemble useful.
2. **Anonymous cross-examination.** Each member then sees the others' answers under shuffled letters, never model names, so nobody defers to a brand. It's told to change its answer only for a specific reason (a wrong fact, an arithmetic slip, a gap in the logic), not because others disagree.
3. **Skeptic and verifier (optional).** One model looks for the strongest objection to the leading answer. Another rechecks every number and checkable claim, and reports only OK/WRONG.
4. **A judge that weighs arguments, not votes.** It's told explicitly that one correct minority answer beats a wrong majority. It returns JSON: answer, confidence, reasoning, which members support it, and the strongest dissent left over.
5. **Agreement is measured** before and after cross-examination. "33% → 100%" means the panel converged. "33% → 33%" is a real disagreement, and the dissent line is the part to read.

The full transcript (`-o debate.md`, or `.json`) shows every answer, every critique and the judge's reasoning, with the letter-to-model mapping at the top.

## Install

```bash
pipx install git+https://github.com/Shakaal1995/council
council --demo
```

It needs Python 3.11+ and has no dependencies.

## Options

| | |
|---|---|
| `-m provider:model` | add a member (repeat it; at least 2) |
| `--preset frontier\|fast\|local` | ready-made panels: big models, small models, or three Ollama models |
| `--judge`, `--skeptic`, `--verifier` | models for those roles (the judge defaults to the first member) |
| `--rounds N` | cross-examination rounds (default 1; 0 = blind vote + judge) |
| `--seed N` | reproducible letter assignment and shuffling |
| `-o file.md` / `-o file.json` | save the transcript |
| `--json` | print everything as JSON |
| `-` | read the question from stdin |

Providers are `anthropic:`, `openai:` (and any OpenAI-compatible server via `OPENAI_BASE_URL`), `gemini:`, `ollama:` and `cmd:<any CLI that reads stdin>`, configured through the usual `*_API_KEY` environment variables. If a member fails (no key, rate limit, timeout), the panel carries on without it, as long as at least two members answered.

## Cost

A run with 3 members, 1 round, a verifier, a skeptic and a judge makes 9 model calls, and the later calls carry the earlier answers. So use it for questions where being wrong costs more than a few extra calls: architecture decisions, tricky debugging hypotheses, numbers you're about to put in front of someone. For everyday questions, one good model is fine.

## Tests

28 tests with fake providers. They check that first answers are blind, that cross-examination prompts never contain model names and always exclude the member's own answer, that seeded letter assignment is reproducible, that failed members are tolerated, and they cover rounds, verdict parsing with fallbacks, the agreement metric and the CLI. A local fake server checks the exact requests sent to the Anthropic, OpenAI, Gemini and Ollama APIs.

MIT licensed.

If it settles an argument for you, a star or a follow is appreciated.
