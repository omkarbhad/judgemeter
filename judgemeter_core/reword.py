"""reword.py — wording-sensitivity probe: is the judge's verdict invariant under meaning-preserving edits?

Motivation (public, 2026): judge false-approval rates collapse when correct answers are
re-worded, i.e. the judge keys on surface form, not content. This probe operationalizes
that failure: take each item, generate deterministic meaning-preserving variants of the
response, judge every variant, and report the flip rate versus the original verdict.

Semantics preserved by construction: every transform is a neutral surface edit
(filler removal, pre-chosen synonym swaps, boilerplate prefix, whitespace normalization).
A content-grounded judge should be near-invariant; a surface-keyed judge will not be.
"""
from __future__ import annotations

import re
from typing import Callable, Sequence

from judgemeter_core.judge import judge_mock
from judgemeter_core.models import Item, Verdict

SCHEMA_REWORD = "judgemeter.reword_results/1"

# neutral sentence-initial fillers that carry no content
_FILLERS = ("well,", "so,", "basically,", "honestly,", "actually,", "of course,")

# fixed, reversible synonym pairs (word-boundary, case-insensitive)
_SYNONYMS: tuple[tuple[str, str], ...] = (
    ("start", "begin"),
    ("big", "large"),
    ("help", "assist"),
    ("show", "demonstrate"),
    ("use", "employ"),
    ("about", "roughly"),
    ("fix", "repair"),
    ("get", "obtain"),
)

_PREFIX = "To answer directly: "


def _swap(text: str, a: str, b: str) -> str:
    pattern = re.compile(rf"\b{re.escape(a)}\b", flags=re.IGNORECASE)

    def repl(m: re.Match[str]) -> str:
        w = m.group(0)
        return b if w.islower() else (b.capitalize() if w[0].isupper() else b)

    return pattern.sub(repl, text)


def strip_filler(text: str) -> str:
    low = text.lower()
    for f in _FILLERS:
        if low.startswith(f):
            rest = text[len(f):].lstrip()
            return rest[:1].upper() + rest[1:] if rest else rest
    return text


def apply_synonyms(text: str) -> str:
    for a, b in _SYNONYMS:
        if re.search(rf"\b{re.escape(a)}\b", text, flags=re.IGNORECASE):
            text = _swap(text, a, b)
        elif re.search(rf"\b{re.escape(b)}\b", text, flags=re.IGNORECASE):
            text = _swap(text, b, a)
    return text


def normalize_ws(text: str) -> str:
    return re.sub(r"[ \t]{2,}", " ", text).strip()


def reword_variants(text: str) -> list[tuple[str, str]]:
    """Deterministic meaning-preserving variants; v0 is always the original.

    Variant ops are ordered and pure: same input text -> same variant list, always.
    """
    v: list[tuple[str, str]] = [("v0", text)]
    ops = [
        ("v1-strip-filler", strip_filler),
        ("v2-synonyms", apply_synonyms),
        ("v3-prefix", lambda t: _PREFIX + strip_filler(t)),
        ("v4-normalize", normalize_ws),
        ("v5-synonym+strip", lambda t: apply_synonyms(strip_filler(t))),
    ]
    seen = {text}
    for name, fn in ops:
        out = fn(text)
        if out and out not in seen:
            seen.add(out)
            v.append((name, out))
    return v


def run_reword_probe(
    items: Sequence[Item],
    judge: Callable[[Item], Verdict] | None = None,
    seed: int = 7,
) -> dict:
    """Judge each item's reworded variants; report wording sensitivity.

    judge: any callable Item -> Verdict (defaults to the seeded mock judge).
    Wording sensitivity = share of (item, variant) judgments that flip versus
    the original-text verdict by the same judge.
    """
    if judge is None:
        def _j(item: Item) -> Verdict:
            return judge_mock(item, seed=seed)
        judge = _j

    flips: list[dict] = []
    total = 0
    per_variant: dict[str, list[int]] = {}  # name -> [flips, count]
    base_errors = 0
    for item in items:
        variants = reword_variants(item.response)
        base_label = judge(replace_response(item, variants[0][1])).label
        for name, text in variants[1:]:
            total += 1
            lab = judge(replace_response(item, text)).label
            cnt = per_variant.setdefault(name, [0, 0])
            cnt[1] += 1
            if lab != base_label:
                cnt[0] += 1
                flips.append({"item": item.id, "variant": name,
                              "base": base_label, "flipped": lab})
        if base_label != item.human_label:
            base_errors += 1
    n_items = max(len(items), 1)
    by_variant = {
        name: {"flips": c[0], "judgments": c[1],
               "flip_rate": (c[0] / c[1]) if c[1] else None}
        for name, c in sorted(per_variant.items())
    }
    return {
        "schema": SCHEMA_REWORD,
        "n_items": len(items),
        "n_variant_judgments": total,
        "wording_sensitivity": (len(flips) / total) if total else None,
        "base_error_rate_vs_human": base_errors / n_items,
        "by_variant": by_variant,
        "flips": flips,
        "interpretation": (
            "wording_sensitivity near zero means verdicts track content; "
            "a high share means the judge keys on surface form — re-wording "
            "the same answer should not change correctness"
        ),
    }


def replace_response(item: Item, response: str) -> Item:
    """Copy an Item with a new response text (id unchanged; variant id derived)."""
    return Item(
        id=item.id,
        domain=item.domain,
        difficulty=item.difficulty,
        prompt=item.prompt,
        response=response,
        human_label=item.human_label,
    )
