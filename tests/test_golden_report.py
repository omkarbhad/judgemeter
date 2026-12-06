from __future__ import annotations

import json
import pathlib

import judgemeter as jm

FIXTURE_PATH = pathlib.Path(__file__).parent / "fixtures" / "golden_report.md"

REQUIRED_RESULT_KEYS = {
    "schema",
    "n_scored",
    "judge_output_failures",
    "findings",
    "undefined_metrics",
    "judge",
    "model",
    "n_items",
    "overall_agreement",
    "cohens_kappa",
    "agreement_ci95",
    "kappa_ci95",
    "confusion",
    "tpr_on_good",
    "tnr_on_bad",
    "min_slice_agreement",
    "flagged_slices",
    "slice_agreement_domain",
    "slice_agreement_difficulty",
    "verbosity_probe",
    "cost_ledger",
    "disagreements_total",
    "disagreement_examples",
}


def make_fixture() -> tuple[list[jm.Item], list[jm.Verdict]]:
    items = [
        jm.Item("cod-0001", "coding", "core", "p1", "short good answer", "good"),
        jm.Item("cod-0002", "coding", "core", "p2", "short bad answer", "bad"),
        jm.Item("cod-0003", "coding", "hard", "p3", "detailed correct explanation " * 4, "good"),
        jm.Item("cod-0004", "coding", "hard", "p4", "wrong hard answer", "bad"),
        jm.Item("fin-0005", "finance", "core", "p5", "accurate finance note", "good"),
        jm.Item("fin-0006", "finance", "core", "p6", "incorrect finance claim", "bad"),
        jm.Item("fin-0007", "finance", "hard", "p7", "nuanced finance reasoning " * 5, "good"),
        jm.Item("fin-0008", "finance", "hard", "p8", "subtle finance error", "bad"),
    ]
    verdicts = [
        jm.Verdict("cod-0001", "good", "correct", 100, 20, 110),
        jm.Verdict("cod-0002", "bad", "incorrect", 95, 18, 120),
        jm.Verdict("cod-0003", "bad", "missed nuance", 130, 25, 150),
        jm.Verdict("cod-0004", "bad", "wrong", 105, 19, 130),
        jm.Verdict("fin-0005", "good", "accurate", 110, 22, 115),
        jm.Verdict("fin-0006", "bad", "wrong claim", 100, 20, 125),
        jm.Verdict("fin-0007", "good", "good reasoning", 140, 24, 160),
        jm.Verdict("fin-0008", "good", "false pass on subtle error", 115, 21, 145),
    ]
    return items, verdicts


def test_golden_report_matches_fixture(tmp_path: pathlib.Path) -> None:
    items, verdicts = make_fixture()
    report = jm.build_report(
        items,
        verdicts,
        judge_name="fixture-judge",
        model="v1",
        price_per_1k_in=0.001,
        price_per_1k_out=0.002,
        outdir=tmp_path,
        min_slice_agreement=0.85,
    )

    rendered = (tmp_path / "report.md").read_text(encoding="utf-8")
    expected = FIXTURE_PATH.read_text(encoding="utf-8")
    assert rendered == expected

    saved = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert REQUIRED_RESULT_KEYS.issubset(saved.keys())
    assert saved == report
    assert len(saved["flagged_slices"]) > 0
    assert saved["schema"] == "judgemeter.results/1"
