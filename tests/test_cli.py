"""CLI contract: every mode honours --judge and --fail-on-warning; exit codes are distinct."""
from __future__ import annotations

import csv
import json
import pathlib
from typing import Any

import pytest

import judgemeter as jm
from test_real_judge import FakeTransport, ok


@pytest.fixture(autouse=True)
def _no_real_key(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jm, "DEFAULT_API_KEY_PATH", tmp_path / "absent-key")
    monkeypatch.delenv("JUDGEMETER_API_KEY", raising=False)


LOCAL = ["--judge", "openai", "--model", "local", "--base-url", "http://127.0.0.1:9/v1"]


def _write(path: pathlib.Path, rows: list[dict[str, str]]) -> pathlib.Path:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def _usage_code(argv: list[str]) -> Any:
    with pytest.raises(SystemExit) as exc:
        jm.main(argv)
    return exc.value.code


def test_exit_codes_are_distinct() -> None:
    assert len({jm.EXIT_OK, jm.EXIT_ERROR, jm.EXIT_USAGE, jm.EXIT_GATE}) == 4


def test_argparse_error_is_usage_not_gate(tmp_path: pathlib.Path) -> None:
    assert _usage_code(["--mode", "nope"]) == jm.EXIT_USAGE
    assert _usage_code(["--mode", "binary", "--out", str(tmp_path)]) == jm.EXIT_USAGE  # no --data
    assert jm.EXIT_USAGE != jm.EXIT_GATE


def test_model_required_with_openai(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _usage_code(["--data", "x.csv", "--judge", "openai", "--out", str(tmp_path)]) == jm.EXIT_USAGE
    assert "--model is required" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        ["--mode", "swap", *LOCAL],                          # openai swap needs pairs data
        ["--mode", "criterion", *LOCAL],                     # openai criterion needs text data
        ["--mode", "swap", "--data", "pairs.csv"],           # mock swap cannot use data
        ["--mode", "binary", "--data", "x.csv", "--rewrite"],
        ["--mode", "criterion", "--data", "c.csv", "--rewrite"],  # fixed CSV labels
        ["--mode", "criterion", "--rubric-v2", "r.json"],    # needs --rewrite
    ],
)
def test_conflicting_flags_are_rejected_not_ignored(argv: list[str], tmp_path: pathlib.Path) -> None:
    assert _usage_code([*argv, "--out", str(tmp_path)]) == jm.EXIT_USAGE


def test_criterion_mode_fail_on_warning(tmp_path: pathlib.Path) -> None:
    # v1 has an instruction_following DEFECT -> gate trips
    assert jm.main(["--mode", "criterion", "--fail-on-warning", "--out", str(tmp_path / "a")]) == jm.EXIT_GATE
    # without the flag the same run passes
    assert jm.main(["--mode", "criterion", "--out", str(tmp_path / "b")]) == jm.EXIT_OK
    # after the rewrite the scored rubric (v2) has no WARN/DEFECT, only INFO
    rc = jm.main(["--mode", "criterion", "--rewrite", "--fail-on-warning", "--out", str(tmp_path / "c")])
    assert rc == jm.EXIT_OK
    res = json.loads((tmp_path / "c" / "criterion_results.json").read_text(encoding="utf-8"))
    assert res["schema"] == "judgemeter.criterion_results/1"
    assert res["findings_rubric"] == "v2"
    assert {f["level"] for f in res["findings"]} == {"INFO"}


def test_swap_mode_fail_on_warning(tmp_path: pathlib.Path) -> None:
    assert jm.main(["--mode", "swap", "--fail-on-warning", "--out", str(tmp_path / "a")]) == jm.EXIT_GATE
    assert (
        jm.main(["--mode", "swap", "--pos-bias", "0", "--fail-on-warning", "--out", str(tmp_path / "b")])
        == jm.EXIT_OK
    )


def test_swap_mode_uses_openai_judge(tmp_path: pathlib.Path) -> None:
    pairs = _write(
        tmp_path / "pairs.csv",
        [{"id": f"p{i}", "prompt": "q", "response_a": f"a{i}", "response_b": f"b{i}"} for i in range(4)],
    )
    t = FakeTransport([], default=ok('{"label": "a"}'))  # always first position, lower-case
    out = tmp_path / "out"
    rc = jm.main(["--mode", "swap", "--data", str(pairs), *LOCAL, "--fail-on-warning", "--out", str(out)],
                 transport=t)
    assert rc == jm.EXIT_GATE
    assert len(t.calls) == 8  # both orders for every pair
    res = json.loads((out / "swap_results.json").read_text(encoding="utf-8"))
    assert res["judge"] == "openai"
    assert res["probe"] == {"position_consistency": 0.0, "flip_rate": 1.0, "n": 4, "n_excluded": 0}
    assert [f["code"] for f in res["findings"]] == ["POSITION-BIAS"]


def test_criterion_mode_uses_openai_judge_with_rubric_text(tmp_path: pathlib.Path) -> None:
    rows = [
        {"item": f"it{i}", "criterion": "instruction_following", "human1": h, "human2": h,
         "prompt": "do x", "response": "did x"}
        for i, h in enumerate(["pass", "fail"] * 3)
    ]
    data = _write(tmp_path / "crit.csv", rows)
    t = FakeTransport([], default=ok('{"label": "PASS"}'))
    out = tmp_path / "out"
    rc = jm.main(["--mode", "criterion", "--data", str(data), *LOCAL, "--rewrite", "--out", str(out)],
                 transport=t)
    assert rc == jm.EXIT_OK
    systems = [c["body"]["messages"][0]["content"] for c in t.calls]
    assert len(systems) == 12  # 6 rows x (v1 + v2)
    assert jm.CRITERION_RUBRIC_V1["instruction_following"] in systems[0]
    assert jm.CRITERION_RUBRIC_V2["instruction_following"] in systems[-1]
    res = json.loads((out / "criterion_results.json").read_text(encoding="utf-8"))
    assert res["judge"] == "openai"
    assert res["rubric_changes"] == [
        {"criterion": "instruction_following", "checklist_items_before": 0, "checklist_items_after": 5}
    ]
    assert res["rubric_v1"]["instruction_following"]["n_judged"] == 6
    report = (out / "criterion_report.md").read_text(encoding="utf-8")
    assert "What changed in the rubric" in report and "Mock judge" not in report


def test_binary_fail_on_warning_for_judge_output_failures(tmp_path: pathlib.Path) -> None:
    data = tmp_path / "d.csv"
    data.write_text(
        "id,domain,difficulty,prompt,response,human_label\n1,a,core,p,r,good\n2,a,core,p,r,bad\n",
        encoding="utf-8",
    )
    t = FakeTransport([ok('{"label": "good"}'), ok("garbage")])
    rc = jm.main(["--data", str(data), *LOCAL, "--min-slice-agreement", "0", "--fail-on-warning",
                  "--out", str(tmp_path / "o")], transport=t)
    assert rc == jm.EXIT_GATE


def test_judge_endpoint_failure_exits_error_and_points_to_checkpoint(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = tmp_path / "d.csv"
    data.write_text("id,domain,difficulty,prompt,response,human_label\n1,a,core,p,r,good\n", encoding="utf-8")
    t = FakeTransport([(401, {}, b"nope")])
    rc = jm.main(["--data", str(data), *LOCAL, "--out", str(tmp_path / "o")], transport=t)
    assert rc == jm.EXIT_ERROR
    assert "re-run the same command to resume" in capsys.readouterr().err
