"""Claim tests for the reword (wording-sensitivity) probe.

Claims made executable:
C1. Transforms are meaning-preserving by construction: deterministic, idempotent
    normalization, and filler removal only touches a fixed neutral-prefix list.
C2. A content-invariant judge scores exactly zero wording sensitivity.
C3. A surface-keyed judge (verdict derived from response hash) is detected:
    sensitivity is far above zero on the same items.
C4. The probe is deterministic: two runs return identical payloads.
C5. Variant generation never returns an empty or duplicate variant list, and
    v0 is always the original text.
"""
from __future__ import annotations

import zlib

import judgemeter as jm


def _item(i: int, response: str, label: str = "good") -> jm.Item:
    return jm.Item(id=f"rw-{i:03d}", domain="coding", difficulty="core",
                   prompt="How do I start the service?",
                   response=response, human_label=label)


def test_c1_transforms_deterministic_and_targeted() -> None:
    assert jm.strip_filler("Well, the fix is simple.") == "The fix is simple."
    assert jm.strip_filler("The fix is simple.") == "The fix is simple."  # untouched
    assert "begin" in jm.apply_synonyms("start the service")
    assert "start" in jm.apply_synonyms("begin the service")  # reversible
    assert jm.normalize_ws("a  b\t\tc") == "a b c"
    assert jm.normalize_ws(jm.normalize_ws("x   y")) == jm.normalize_ws("x   y")


def test_c2_invariant_judge_zero_sensitivity() -> None:
    items = [_item(i, f"Well, service start is {i} big.", "good") for i in range(12)]

    def invariant(item: jm.Item) -> jm.Verdict:
        # verdict depends only on the item id, never on response text
        return jm.Verdict(item.id, item.human_label, "invariant", 0, 0, 0)

    res = jm.run_reword_probe(items, judge=invariant)
    assert res["wording_sensitivity"] == 0.0
    assert res["n_variant_judgments"] > 0
    assert not res["flips"]


def test_c3_surface_keyed_judge_detected() -> None:
    items = [_item(i, f"So, we start the big service variant {i}.", "good")
             for i in range(60)]

    def surface_keyed(item: jm.Item) -> jm.Verdict:
        h = zlib.crc32(item.response.encode("utf-8"))
        return jm.Verdict(item.id, "good" if h % 3 else "bad", "surface", 0, 0, 0)

    res = jm.run_reword_probe(items, judge=surface_keyed)
    # independent hashing => expected flip share is large; claim a conservative floor
    assert res["wording_sensitivity"] > 0.30
    assert all(f["base"] != f["flipped"] for f in res["flips"])


def test_c4_probe_deterministic() -> None:
    items = [_item(i, f"Actually, help me fix {i} big bugs roughly.",
                    "good" if i % 2 else "bad") for i in range(20)]
    a = jm.run_reword_probe(items)
    b = jm.run_reword_probe(items)
    assert a == b


def test_c5_variant_list_properties() -> None:
    variants = jm.reword_variants("Well, start the big service and use it.")
    assert variants[0][0] == "v0" and variants[0][1] == \
        "Well, start the big service and use it."
    texts = [t for _, t in variants]
    assert len(texts) == len(set(texts)), "variants must be unique"
    assert all(t for t in texts), "no empty variants"
    # reworded text stays non-trivially similar in length (surface edits only)
    for name, t in variants[1:]:
        assert abs(len(t) - len(texts[0])) < max(40, len(texts[0])), name
