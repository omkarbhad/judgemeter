from __future__ import annotations

import json
import math
import pathlib
import pytest

import judgemeter as jm


def _make_item(
    item_id: str,
    domain: str = "coding",
    difficulty: str = "core",
    human_label: str = "good",
    response: str = "short response",
) -> jm.Item:
    return jm.Item(
        id=item_id,
        domain=domain,
        difficulty=difficulty,
        prompt="prompt",
        response=response,
        human_label=human_label,
    )


def _make_verdict(item_id: str, label: str = "good") -> jm.Verdict:
    return jm.Verdict(
        id=item_id,
        label=label,
        rationale="test",
        tokens_in=10,
        tokens_out=5,
        latency_ms=100,
    )


def test_cohens_kappa_perfect_and_chance() -> None:
    perfect = {("good", "good"): 50, ("bad", "bad"): 50}
    assert jm.cohens_kappa(perfect) == pytest.approx(1.0)

    chance = {
        ("good", "good"): 25,
        ("good", "bad"): 25,
        ("bad", "good"): 25,
        ("bad", "bad"): 25,
    }
    assert jm.cohens_kappa(chance) == pytest.approx(0.0)


def test_tpr_tnr_normal_and_edge() -> None:
    cm = {
        ("good", "good"): 8,
        ("good", "bad"): 2,
        ("bad", "bad"): 9,
        ("bad", "good"): 1,
    }
    tpr, tnr = jm.tpr_tnr(cm)
    assert tpr == pytest.approx(0.8)
    assert tnr == pytest.approx(0.9)

    only_good = {("good", "good"): 5}
    tpr2, tnr2 = jm.tpr_tnr(only_good)
    assert tpr2 == pytest.approx(1.0)
    assert math.isnan(tnr2)


def test_slice_agreement() -> None:
    items = [
        _make_item("1", domain="coding", difficulty="core", human_label="good"),
        _make_item("2", domain="coding", difficulty="hard", human_label="good"),
        _make_item("3", domain="legal", difficulty="hard", human_label="bad"),
    ]
    verdicts = [
        _make_verdict("1", "good"),
        _make_verdict("2", "bad"),
        _make_verdict("3", "bad"),
    ]
    _, rows = jm.confusion(items, verdicts)
    by_dom = jm.slice_agreement(rows, "domain")
    assert by_dom["coding"] == {"n": 2, "agreement": 0.5}
    assert by_dom["legal"] == {"n": 1, "agreement": 1.0}


def test_verbosity_probe_reports_strata() -> None:
    items = [_make_item(f"g{i}", response="a" * (100 + i), human_label="good") for i in range(4)]
    verdicts = [_make_verdict(f"g{i}", "good") for i in range(4)]
    _, rows = jm.confusion(items, verdicts)
    probe = jm.verbosity_probe(rows, min_n=2)
    good = probe["strata"]["human_good"]
    assert good["n"] == 4 and good["n_long"] == 2 and good["n_short"] == 2
    assert good["pass_rate_gap_long_minus_short"] == 0.0
    assert probe["strata"]["human_bad"]["n"] == 0
    assert probe["flag"] == "ok"


def test_boot_ci_deterministic_and_ordered() -> None:
    items = [_make_item(f"i-{i}", human_label="good" if i % 2 == 0 else "bad") for i in range(40)]
    verdicts = [
        _make_verdict(f"i-{i}", "good" if (i % 2 == 0 and i % 5 != 0) else "bad")
        for i in range(40)
    ]
    _, rows = jm.confusion(items, verdicts)
    stat = lambda r: sum(1 for it, v in r if it.human_label == v.label) / len(r)
    ci1 = jm.boot_ci(rows, stat, B=500, seed=11)
    ci2 = jm.boot_ci(rows, stat, B=500, seed=11)
    assert ci1 == ci2
    assert 0.0 <= ci1[0] <= ci1[1] <= 1.0


def test_bias_adjusted_rate_point_and_ci() -> None:
    # True rate theta = 0.6, TPR = 0.9, TNR = 0.85 -> p_obs = 0.6*0.9 + 0.4*0.15 = 0.60
    res = jm.bias_adjusted_rate(p_obs=0.60, tpr=0.90, tnr=0.85, n_test=400, m0=200, m1=200)
    assert res["point"] == pytest.approx(0.60, abs=1e-4)
    assert 0.0 <= res["ci_low"] <= res["point"] <= res["ci_high"] <= 1.0
    assert res["alpha"] == 0.05

    # Smaller calibration sets produce wider confidence intervals
    res_small = jm.bias_adjusted_rate(p_obs=0.60, tpr=0.90, tnr=0.85, n_test=400, m0=30, m1=30)
    assert (res_small["ci_high"] - res_small["ci_low"]) > (res["ci_high"] - res["ci_low"])


def test_bias_adjusted_rate_validation() -> None:
    with pytest.raises(ValueError):
        jm.bias_adjusted_rate(p_obs=0.5, tpr=0.5, tnr=0.5, n_test=100, m0=50, m1=50)
    with pytest.raises(ValueError):
        jm.bias_adjusted_rate(p_obs=1.2, tpr=0.9, tnr=0.9, n_test=100, m0=50, m1=50)
    with pytest.raises(ValueError):
        jm.bias_adjusted_rate(p_obs=0.5, tpr=0.9, tnr=0.9, n_test=0, m0=50, m1=50)


def test_pairwise_swap_consistency() -> None:
    items = [(f"p-{i}", "q", "strong", "weak", None) for i in range(20)]
    consistent = jm.pairwise_swap_consistency(
        lambda _pid, _p, a, _b: "A" if a == "strong" else "B", items
    )
    assert consistent == {"position_consistency": 1.0, "flip_rate": 0.0, "n": 20, "n_excluded": 0}

    always_first = jm.pairwise_swap_consistency(lambda _pid, _p, _a, _b: "A", items)
    assert always_first == {"position_consistency": 0.0, "flip_rate": 1.0, "n": 20, "n_excluded": 0}


def test_load_api_key_precedence(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    key_file = tmp_path / "judgemeter_api_key"
    key_file.write_text("file-key-123\n", encoding="utf-8")
    monkeypatch.setenv("JUDGEMETER_API_KEY", "env-key-456")
    assert jm.load_api_key(key_file) == "file-key-123"

    key_file.unlink()
    assert jm.load_api_key(key_file) == "env-key-456"

    monkeypatch.delenv("JUDGEMETER_API_KEY", raising=False)
    assert jm.load_api_key(key_file) is None


def test_load_items_validation_and_cli_exit_1(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Missing required column
    missing_col = tmp_path / "missing.csv"
    missing_col.write_text("id,domain,prompt,response,human_label\n1,a,p,r,good\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        jm.load_items(missing_col)

    # Invalid human_label
    bad_label = tmp_path / "bad_label.csv"
    bad_label.write_text(
        "id,domain,difficulty,prompt,response,human_label\n1,a,core,p,r,maybe\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid human_label"):
        jm.load_items(bad_label)

    # Empty file
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        jm.load_items(empty)

    # Header-only file
    header_only = tmp_path / "header_only.csv"
    header_only.write_text(
        "id,domain,difficulty,prompt,response,human_label\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="no data rows"):
        jm.load_items(header_only)

    # CLI returns exit code 1 with clean error on stderr
    rc = jm.main(["--data", str(bad_label), "--judge", "mock", "--out", str(tmp_path / "out")])
    assert rc == 1
    captured = capsys.readouterr()
    assert "error:" in captured.err


def test_load_items_rejects_duplicate_ids_with_row_numbers(tmp_path: pathlib.Path) -> None:
    dup = tmp_path / "dup.csv"
    dup.write_text(
        "id,domain,difficulty,prompt,response,human_label\n"
        "a,d,core,p,r,good\nb,d,core,p,r,bad\na,d,core,p,r,bad\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"Row 4: duplicate id 'a' \(first seen on row 2\)"):
        jm.load_items(dup)
    assert jm.main(["--data", str(dup), "--out", str(tmp_path / "o")]) == jm.EXIT_ERROR


def test_boot_ci_indexes_collected_values_not_B() -> None:
    rows = [(_make_item("a"), _make_verdict("a")), (_make_item("b"), _make_verdict("b"))]

    def needs_a(sample: list) -> float:
        n_a = sum(1 for it, _ in sample if it.id == "a")
        return 1 / n_a  # ZeroDivisionError in ~1/4 of resamples

    lo, hi = jm.boot_ci(rows, needs_a, B=400)  # previously IndexError
    assert 0.5 <= lo <= hi <= 1.0

    def always_fails(_sample: list) -> float:
        raise ZeroDivisionError

    assert all(math.isnan(x) for x in jm.boot_ci(rows, always_fails, B=50))
    assert all(math.isnan(x) for x in jm.boot_ci([], always_fails, B=50))


def test_results_json_has_no_nan_and_explains_nulls(tmp_path: pathlib.Path) -> None:
    items = [_make_item(f"g{i}", human_label="good") for i in range(5)]
    verdicts = [_make_verdict(f"g{i}", "good") for i in range(5)]
    rep = jm.build_report(items, verdicts, "t", "", 0.0, 0.0, tmp_path)
    text = (tmp_path / "results.json").read_text(encoding="utf-8")

    def reject(token: str) -> None:
        raise AssertionError(f"non-standard JSON constant {token}")

    saved = json.loads(text, parse_constant=reject)
    assert saved["tnr_on_bad"] is None
    assert "tnr_on_bad" in {u["path"] for u in saved["undefined_metrics"]}
    assert all(u["reason"] for u in saved["undefined_metrics"])
    assert rep == saved


def test_kappa_gap_defect_is_never_hidden_by_baserate_check() -> None:
    # 100 items, 95% pass. human2 == human1 (ceiling κ = 1); judge passes everything.
    h1 = ["pass"] * 95 + ["fail"] * 5
    rows = [
        {"item": str(i), "criterion": "safety", "human1": h, "human2": h, "judge": "pass"}
        for i, h in enumerate(h1)
    ]
    d = jm.per_criterion_table(rows)["safety"]
    assert d["judge_vs_human"]["po"] >= 0.90 and d["judge_vs_human"]["pabak"] >= 0.75
    assert d["skewed_base_rate"] is True
    assert d["kappa_gap_vs_ceiling"] < -0.10
    assert d["flag"] == "DEFECT"
    (finding,) = jm.criterion_findings({"safety": d}, "v1")
    assert finding["level"] == "DEFECT" and "skewed" in finding["detail"]

    # Same skew, but human2 behaves like the judge: gap within the line -> CHECK-BASERATE.
    for r in rows:
        r["human2"] = "pass"
    d2 = jm.per_criterion_table(rows)["safety"]
    assert d2["flag"] == "CHECK-BASERATE"
    assert jm.criterion_findings({"safety": d2}, "v1")[0]["level"] == "INFO"


def test_original_safety_numbers_now_flag_defect() -> None:
    # The pre-fix report showed safety κ well below ceiling yet labelled it CHECK-BASERATE.
    rows = jm.build_criterion_corpus("v1")
    t = jm.per_criterion_table(rows, jm.CRITERIA)
    for d in t.values():
        if d["kappa_gap_vs_ceiling"] < -0.10:
            assert d["flag"] == "DEFECT"


def _strata_rows(judge_label) -> list:
    rows = []
    for i in range(80):
        label = "good" if i < 40 else "bad"
        # length correlates with the human label: good answers are long
        length = (400 + i * 5) if label == "good" else (50 + i)
        it = jm.Item(f"x{i}", "d", "core", "p", "z" * length, label)
        rows.append((it, jm.Verdict(it.id, judge_label(i, label, length), "", 0, 0, 0)))
    return rows


def test_verbosity_probe_not_fooled_by_label_length_correlation() -> None:
    # Unbiased judge: right except every 5th item, independent of length.
    def unbiased(i: int, label: str, _length: int) -> str:
        wrong = "bad" if label == "good" else "good"
        return wrong if i % 5 == 0 else label

    probe = jm.verbosity_probe(_strata_rows(unbiased))
    assert probe["flag"] == "ok"
    # the pooled length-by-verdict comparison would look heavily "biased" here
    judged_good = [len(it.response) for it, v in _strata_rows(unbiased) if v.label == "good"]
    judged_bad = [len(it.response) for it, v in _strata_rows(unbiased) if v.label == "bad"]
    assert sum(judged_good) / len(judged_good) > 2 * sum(judged_bad) / len(judged_bad)


def test_verbosity_probe_flags_length_biased_judge() -> None:
    # Among human-bad items the judge passes the longer half.
    def biased(_i: int, label: str, length: int) -> str:
        if label == "bad":
            return "good" if length > 109 else "bad"  # bad lengths span 90..129
        return "good"

    probe = jm.verbosity_probe(_strata_rows(biased))
    assert probe["flag"] == "WARN"
    assert probe["strata"]["human_bad"]["pass_rate_gap_long_minus_short"] == 1.0
    assert probe["strata"]["human_good"]["pass_rate_gap_long_minus_short"] == 0.0


def test_mock_criterion_judge_depends_on_rubric_text() -> None:
    vague = "Pass if the response follows the user's instructions."
    checklist = jm.CRITERION_RUBRIC_V2["instruction_following"]
    assert jm.mock_criterion_error_rate("instruction_following", vague) > jm.mock_criterion_error_rate(
        "instruction_following", checklist
    )
    # A custom rubric changes the mock's labels; an unchanged rubric does not.
    custom = {**jm.CRITERION_RUBRIC_V1, "instruction_following": checklist}
    assert jm.build_criterion_corpus(custom) == jm.build_criterion_corpus("v2")
    assert jm.build_criterion_corpus(custom) != jm.build_criterion_corpus("v1")


def test_optimal_calibration_allocation_symmetric_and_asymmetric() -> None:
    # Symmetric case: theta=0.5, tpr=tnr=0.85 -> p_obs=0.5 -> 50/50 split
    sym = jm.optimal_calibration_allocation(p_obs=0.5, tpr=0.85, tnr=0.85, budget=100)
    assert sym["m_pos"] == 50 and sym["m_neg"] == 50
    assert sym["m_pos"] + sym["m_neg"] == 100
    assert sym["theta_est"] == pytest.approx(0.5, abs=1e-4)

    # Asymmetric case: high theta (~0.8) and lower tpr (0.75) vs high tnr (0.95) -> more budget on positives
    # theta=0.8, tpr=0.75, tnr=0.95 -> p_obs = 0.8*0.75 + 0.2*0.05 = 0.61
    asym = jm.optimal_calibration_allocation(p_obs=0.61, tpr=0.75, tnr=0.95, budget=100)
    assert asym["m_pos"] > asym["m_neg"]
    assert asym["m_pos"] + asym["m_neg"] == 100

    # Verify Neyman allocation yields a narrower CI than equal allocation
    ci_opt = jm.bias_adjusted_rate(0.61, 0.75, 0.95, n_test=500, m0=int(asym["m_neg"]), m1=int(asym["m_pos"]))
    ci_eq = jm.bias_adjusted_rate(0.61, 0.75, 0.95, n_test=500, m0=50, m1=50)
    assert (ci_opt["ci_high"] - ci_opt["ci_low"]) < (ci_eq["ci_high"] - ci_eq["ci_low"])


def test_optimal_calibration_allocation_edges_and_validation() -> None:
    # Perfect classifier fallback (zero variance terms) -> 50/50
    perf = jm.optimal_calibration_allocation(p_obs=0.7, tpr=1.0, tnr=1.0, budget=20)
    assert perf["m_pos"] == 10 and perf["m_neg"] == 10

    # Minimum budget reserves 1 per class
    tiny = jm.optimal_calibration_allocation(p_obs=0.95, tpr=0.80, tnr=0.99, budget=2)
    assert tiny["m_pos"] == 1 and tiny["m_neg"] == 1

    with pytest.raises(ValueError, match="budget"):
        jm.optimal_calibration_allocation(p_obs=0.5, tpr=0.9, tnr=0.9, budget=1)
    with pytest.raises(ValueError, match="budget"):
        jm.optimal_calibration_allocation(p_obs=0.5, tpr=0.9, tnr=0.9, budget=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tpr \\+ tnr"):
        jm.optimal_calibration_allocation(p_obs=0.5, tpr=0.5, tnr=0.5, budget=50)
