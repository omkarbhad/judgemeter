"""Unit and CLI tests for run-to-run regression diff (--mode diff / compare_runs)."""
from __future__ import annotations

import json
import pathlib
from typing import Any

import pytest

import judgemeter as jm


def _make_run(
    *,
    agreement: float = 0.90,
    kappa: float = 0.80,
    tpr: float = 0.90,
    tnr: float = 0.90,
    usd_total: float = 0.10,
    usd_per_verdict: float = 0.001,
    flagged_slices: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "schema": jm.SCHEMA_RESULTS,
        "judge": "mock",
        "model": "v1",
        "overall_agreement": agreement,
        "cohens_kappa": kappa,
        "tpr_on_good": tpr,
        "tnr_on_bad": tnr,
        "flagged_slices": flagged_slices or [],
        "cost_ledger": {
            "usd_total": usd_total,
            "usd_per_verdict": usd_per_verdict,
        },
    }


def _write_json(path: pathlib.Path, payload: dict[str, Any]) -> pathlib.Path:
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return path


def test_compare_runs_detects_kappa_and_slice_regressions() -> None:
    base = _make_run(agreement=0.90, kappa=0.80, usd_total=0.10, usd_per_verdict=0.001)
    cand = _make_run(
        agreement=0.82,
        kappa=0.68,
        usd_total=0.15,
        usd_per_verdict=0.0015,
        flagged_slices=[{"axis": "slice_agreement_difficulty", "slice": "hard", "agreement": 0.72, "n": 40}],
    )
    diff = jm.compare_runs(base, cand, max_kappa_drop=0.05)
    assert diff["schema"] == jm.SCHEMA_DIFF
    assert diff["verdict"] == "REGRESSED"
    assert diff["delta"]["agreement"] == pytest.approx(-0.08)
    assert diff["delta"]["cohens_kappa"] == pytest.approx(-0.12)
    assert diff["delta"]["usd_total"] == pytest.approx(0.05)
    assert len(diff["newly_degraded_slices"]) == 1
    codes = {f["code"] for f in diff["findings"]}
    assert codes == {"KAPPA-REGRESSION", "SLICE-REGRESSION"}


def test_compare_runs_improved_and_unchanged() -> None:
    base = _make_run(
        agreement=0.85,
        kappa=0.70,
        flagged_slices=[{"axis": "slice_agreement_difficulty", "slice": "hard", "agreement": 0.75, "n": 40}],
    )
    better = _make_run(agreement=0.92, kappa=0.84, flagged_slices=[])
    diff = jm.compare_runs(base, better)
    assert diff["verdict"] == "IMPROVED"
    assert diff["findings"] == []
    assert len(diff["resolved_slices"]) == 1

    same = jm.compare_runs(better, better)
    assert same["verdict"] == "UNCHANGED"
    assert same["findings"] == []


def test_compare_runs_validation() -> None:
    with pytest.raises(ValueError, match="max_kappa_drop"):
        jm.compare_runs(_make_run(), _make_run(), max_kappa_drop=-0.01)


def test_cli_diff_mode_gate_and_outputs(tmp_path: pathlib.Path) -> None:
    a = _write_json(tmp_path / "a.json", _make_run(kappa=0.82))
    b = _write_json(tmp_path / "b.json", _make_run(kappa=0.70))
    out = tmp_path / "diff_out"

    # Exceeds default max_kappa_drop=0.05 -> EXIT_GATE under --fail-on-warning
    rc = jm.main(["--mode", "diff", "--baseline", str(a), "--candidate", str(b), "--fail-on-warning", "--out", str(out)])
    assert rc == jm.EXIT_GATE == 3
    saved = json.loads((out / "diff_results.json").read_text(encoding="utf-8"))
    assert saved["verdict"] == "REGRESSED"
    assert (out / "diff_report.md").is_file()

    # Relaxed threshold -> EXIT_OK
    rc_ok = jm.main([
        "--mode", "diff", "--baseline", str(a), "--candidate", str(b),
        "--max-kappa-drop", "0.20", "--fail-on-warning", "--out", str(tmp_path / "diff_ok"),
    ])
    assert rc_ok == jm.EXIT_OK


def test_cli_diff_mode_newly_degraded_slice_trips_gate(tmp_path: pathlib.Path) -> None:
    a = _write_json(tmp_path / "a.json", _make_run(kappa=0.80, flagged_slices=[]))
    b = _write_json(
        tmp_path / "b.json",
        _make_run(
            kappa=0.80,
            flagged_slices=[{"axis": "slice_agreement_domain", "slice": "legal", "agreement": 0.78, "n": 25}],
        ),
    )
    rc = jm.main([
        "--mode", "diff", "--baseline", str(a), "--candidate", str(b),
        "--fail-on-warning", "--out", str(tmp_path / "slice_reg"),
    ])
    assert rc == jm.EXIT_GATE


def test_cli_diff_mode_usage_and_input_errors(tmp_path: pathlib.Path) -> None:
    with pytest.raises(SystemExit) as exc:
        jm.main(["--mode", "diff", "--out", str(tmp_path)])
    assert exc.value.code == jm.EXIT_USAGE

    with pytest.raises(SystemExit) as exc2:
        jm.main(["--mode", "binary", "--data", "x.csv", "--baseline", "a.json", "--out", str(tmp_path)])
    assert exc2.value.code == jm.EXIT_USAGE

    bad = tmp_path / "bad.json"
    bad.write_text('{"not": "a results file"}', encoding="utf-8")
    good = _write_json(tmp_path / "good.json", _make_run())
    rc = jm.main(["--mode", "diff", "--baseline", str(bad), "--candidate", str(good), "--out", str(tmp_path / "o")])
    assert rc == jm.EXIT_ERROR
