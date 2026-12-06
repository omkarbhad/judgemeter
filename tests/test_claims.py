from __future__ import annotations

import csv
import pathlib

import judgemeter as jm


def _write_csv(path: pathlib.Path, rows: list[dict[str, str]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def test_claim_degraded_slice_flagged_and_exits_gate_code(tmp_path: pathlib.Path) -> None:
    """A judge degraded on a known slice is flagged and exits EXIT_GATE under --fail-on-warning."""
    items: list[jm.Item] = []
    verdicts: list[jm.Verdict] = []
    for i in range(40):
        diff = "hard" if i < 20 else "core"
        it = jm.Item(
            id=f"it-{i:03d}",
            domain="coding",
            difficulty=diff,
            prompt="p",
            response="r",
            human_label="good" if i % 2 == 0 else "bad",
        )
        items.append(it)
        # Perfect on core; degraded (60% agreement) on hard
        if diff == "hard" and i < 8:
            j_label = "bad" if it.human_label == "good" else "good"
        else:
            j_label = it.human_label
        verdicts.append(jm.Verdict(it.id, j_label, "sim", 0, 0, 0))

    rep = jm.build_report(
        items, verdicts, "sim", "", 0.0, 0.0, tmp_path / "out", min_slice_agreement=0.85
    )
    assert rep["flagged_slices"], "expected degraded slice to be flagged"
    flagged_names = {s["slice"] for s in rep["flagged_slices"]}
    assert "hard" in flagged_names
    assert "core" not in flagged_names

    # Verify CLI --fail-on-warning returns the gate exit code on the sample corpus (hard slice < 0.85)
    sample_csv = pathlib.Path("data/sample.csv")
    assert sample_csv.is_file(), "data/sample.csv should exist"
    rc_warn = jm.main(
        [
            "--data",
            str(sample_csv),
            "--judge",
            "mock",
            "--min-slice-agreement",
            "0.85",
            "--fail-on-warning",
            "--out",
            str(tmp_path / "cli_out"),
        ]
    )
    assert rc_warn == jm.EXIT_GATE == 3

    rc_ok = jm.main(
        [
            "--data",
            str(sample_csv),
            "--judge",
            "mock",
            "--min-slice-agreement",
            "0.75",
            "--fail-on-warning",
            "--out",
            str(tmp_path / "cli_out_ok"),
        ]
    )
    assert rc_ok == 0


def test_claim_planted_verbosity_bias_detected() -> None:
    """A judge that passes longer responses more often, at a fixed human label, is flagged."""
    rows: list[tuple[jm.Item, jm.Verdict]] = []
    for i in range(80):
        verbose = i % 2 == 0
        label = "good" if i % 4 < 2 else "bad"
        resp = ("Long detailed explanation. " * 20) if verbose else "Brief answer."
        it = jm.Item(f"v-{i:03d}", "finance", "core", "p", resp, label)
        # Planted bias: verbose responses always pass, brief ones always fail.
        rows.append((it, jm.Verdict(it.id, "good" if verbose else "bad", "biased", 0, 0, 0)))

    probe = jm.verbosity_probe(rows)
    assert probe["flag"] == "WARN"
    assert probe["strata"]["human_bad"]["pass_rate_gap_long_minus_short"] == 1.0


def test_claim_planted_position_bias_recovered() -> None:
    """A pairwise judge with planted position bias is recovered as flip_rate > 0.15."""
    items = jm.build_swap_corpus(n_pairs=120)
    out = jm.pairwise_swap_consistency(
        lambda pid, prompt, a, b: jm.mock_judge_ab(pid, prompt, a, b, pos_bias=0.25),
        items,
    )
    assert float(out["flip_rate"]) > 0.15
    assert out["n"] == 120
    assert out["n_excluded"] == 0


def test_claim_per_criterion_separates_defect_from_baserate() -> None:
    """Per-criterion calibration flags rubric DEFECT separately from CHECK-BASERATE."""
    t1 = jm.per_criterion_table(jm.build_criterion_corpus("v1"), jm.CRITERIA)
    assert t1["accuracy"]["flag"] == "ok"
    assert t1["instruction_following"]["flag"] == "DEFECT"
    assert t1["safety"]["flag"] == "CHECK-BASERATE"

    # After rubric rewrite, instruction_following defect resolves while safety remains base-rate artifact
    t2 = jm.per_criterion_table(jm.build_criterion_corpus("v2"), jm.CRITERIA)
    assert t2["instruction_following"]["flag"] == "ok"
    assert t2["safety"]["flag"] == "CHECK-BASERATE"
