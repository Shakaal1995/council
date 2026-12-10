"""Scripted members for `council --demo`: runs offline, shows the protocol.

The question is the classic bat-and-ball problem. One member gives the
intuitive wrong answer ($0.10), one gets it right, one is contrarian. In
cross-examination the wrong member is shown the algebra and corrects
itself, and the judge sides with the argument rather than the first vote.
"""

from __future__ import annotations

from . import providers
from .providers import Completion, Request


def _demo(name: str, r: Request) -> Completion:
    cross = "Other answers" in r.prompt
    if name == "fast-thinker":
        text = ("CRITIQUE:\n- Answer with x + (x + 1.00) = 1.10 is right; my $0.10 makes the bat $1.10 and the total $1.20.\n"
                "Revised: 2x = 0.10, x = 0.05.\nANSWER: $0.05") if cross else \
               "Bat is a dollar, total is 1.10, so the ball is the rest.\nANSWER: $0.10"
    elif name == "careful":
        text = ("CRITIQUE:\n- $0.10 fails the check: 0.10 + 1.10 = 1.20.\n- $0.05 checks out: 0.05 + 1.05 = 1.10.\nANSWER: $0.05") if cross else \
               "Let ball = x, bat = x + 1.00. Then 2x + 1.00 = 1.10, so x = 0.05. Check: 0.05 + 1.05 = 1.10.\nANSWER: $0.05"
    elif name == "contrarian":
        text = ("CRITIQUE:\n- I questioned the premise, but the question is well-posed; the algebra in the others holds.\nANSWER: $0.05") if cross else \
               "Could 'costs $1.00 more' mean the bat costs exactly $1.00? Then the ball is $0.10. Ambiguous wording.\nANSWER: $0.05 (if 'more than' is read literally)"
    elif name == "verifier":
        text = "OK: 0.05 + 1.05 = 1.10\nOK: 1.05 - 0.05 = 1.00\nWRONG: 0.10 + 1.10 = 1.20, not 1.10"
    elif name == "skeptic":
        text = "The only objection is a misreading of 'more than' as 'is'. Read as written, $0.05 is forced.\nVERDICT: holds"
    else:  # judge
        text = ('{"answer": "$0.05", "confidence": 0.97, "reasoning": "Setting ball = x gives x + (x + 1.00) = 1.10, so x = 0.05. '
                'The initial $0.10 answer fails the total check (1.20), and its author corrected it under cross-examination.", '
                '"supported_by": ["A", "B", "C"], "dissent": "One member initially flagged ambiguity in \\"costs $1.00 more\\"; '
                'read literally there is none."}')
    return Completion(text, "demo", name, len(r.prompt.split()), len(text.split()), latency_ms=0.0)


def install() -> None:
    providers.PROVIDERS["demo"] = _demo
