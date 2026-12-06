"""Binary calibration report generation and run-to-run regression diff."""
from __future__ import annotations

import json
import os
import statistics
from collections import defaultdict
from typing import Any, Mapping, Sequence

from judgemeter_core.judge import _failure_finding, judge_output_failures
from judgemeter_core.metrics import (
    boot_ci,
    cohens_kappa,
    confusion,
    slice_agreement,
    tpr_tnr,
    verbosity_probe,
)
from judgemeter_core.models import (
    DEFAULT_MAX_FAILURE_RATE,
    DEFAULT_MAX_KAPPA_DROP,
    GATE_LEVELS,
    SCHEMA_DIFF,
    SCHEMA_RESULTS,
    Item,
    ReportConfig,
    Verdict,
    _fmt,
    write_json,
)


def disagreement_examples(
    rows: Sequence[tuple[Item, Verdict]], cap: int = 10
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    fp = [
        {
            "id": it.id,
            "domain": it.domain,
            "difficulty": it.difficulty,
            "human": it.human_label,
            "judge": v.label,
            "len": len(it.response),
            "rationale": v.rationale[:100],
        }
        for it, v in rows
        if it.human_label != v.label
    ]
    return fp[:cap], fp


def _collect_flagged_slices(
    domain_slices: Mapping[str, Mapping[str, int | float]],
    difficulty_slices: Mapping[str, Mapping[str, int | float]],
    min_slice_agreement: float,
) -> list[dict[str, Any]]:
    flagged: list[dict[str, Any]] = []
    for axis_name, slices in (
        ("slice_agreement_domain", domain_slices),
        ("slice_agreement_difficulty", difficulty_slices),
    ):
        for slice_name, d in slices.items():
            if float(d["agreement"]) < min_slice_agreement:
                flagged.append(
                    {
                        "axis": axis_name,
                        "slice": slice_name,
                        "agreement": round(float(d["agreement"]), 4),
                        "n": int(d["n"]),
                    }
                )
    return flagged


def _build_findings(
    failures: dict[str, Any],
    flagged_slices: Sequence[Mapping[str, Any]],
    verbosity: Mapping[str, Any],
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = _failure_finding(failures)
    for s in flagged_slices:
        findings.append(
            {
                "code": "SLICE-BELOW-THRESHOLD",
                "level": "WARN",
                "detail": f"{s['axis']} slice '{s['slice']}' is below min_slice_agreement",
            }
        )
    if verbosity["flag"] == "WARN":
        findings.append(
            {
                "code": "VERBOSITY-BIAS",
                "level": "WARN",
                "detail": "judge pass rate differs between longer and shorter responses with the same human label",
            }
        )
    return findings


def _render_slices_and_verbosity(report: Mapping[str, Any]) -> list[str]:
    min_slice = report["min_slice_agreement"]
    verbosity = report["verbosity_probe"]
    md = [f"## Agreement by slice (threshold: {min_slice:.0%})"]
    for axis in ("slice_agreement_domain", "slice_agreement_difficulty"):
        md.append(f"**{axis}**")
        for k2, d in report[axis].items():
            flag = "  ⚠️" if d["agreement"] < min_slice else ""
            md.append(f"- {k2}: {d['agreement']:.1%} (n={d['n']}){flag}")
        md.append("")
    md.extend([
        "## Verbosity bias probe (within human-label strata)",
        (
            f"Judge pass rate on the longer vs shorter half of each stratum; WARN when any gap "
            f"reaches {verbosity['min_gap']} with at least {verbosity['min_n_per_half']} items per half."
        ),
    ])
    for name, s in verbosity["strata"].items():
        md.append(
            f"- {name}: n={s['n']}, pass rate long {_fmt(s['judge_pass_rate_long'], '')} "
            f"(n={s['n_long']}) vs short {_fmt(s['judge_pass_rate_short'], '')} (n={s['n_short']}), "
            f"gap {_fmt(s['pass_rate_gap_long_minus_short'], '+')}"
        )
    md.append(f"- flag: {verbosity['flag']}")
    return md


def render_report_md(report: Mapping[str, Any], saved: Mapping[str, Any]) -> str:
    """Render binary calibration report markdown (matches golden report contract)."""
    judge_name, model = report["judge"], report["model"]
    agree_ci, kappa_ci = report["agreement_ci95"], report["kappa_ci95"]
    findings, failures, ex = report["findings"], report["judge_output_failures"], report["disagreement_examples"]
    md = [
        f"# Judge calibration report — {judge_name}{'/' + model if model else ''}",
        "",
        (
            f"**{report['n_scored']} scored of {report['n_items']} items · "
            f"agreement {_fmt(report['overall_agreement'], '.1%')} "
            f"(95% CI {_fmt(agree_ci[0], '')}–{_fmt(agree_ci[1], '')}) · "
            f"Cohen's κ {_fmt(report['cohens_kappa'], '.3f')} (CI {_fmt(kappa_ci[0], '')}–{_fmt(kappa_ci[1], '')}) · "
            f"TPR(good) {_fmt(report['tpr_on_good'], '.3f')} · TNR(bad) {_fmt(report['tnr_on_bad'], '.3f')}**"
        ),
        "", "| metric | value |", "|---|---|",
    ]
    for key in ("overall_agreement", "agreement_ci95", "cohens_kappa", "kappa_ci95", "tpr_on_good", "tnr_on_bad"):
        md.append(f"| {key} | {saved[key]} |")
    md.extend(["", "## Findings"])
    md.extend([f"- **{f_['level']}** `{f_['code']}`: {f_['detail']}" for f_ in findings] or ["- none"])
    md.extend([
        "", "## Judge output failures",
        (
            f"- {failures['n_failed']} of {failures['n_calls']} outputs unusable "
            f"({failures['n_unparseable']} unparseable, {failures['n_invalid_label']} invalid label); "
            f"rate {failures['failure_rate']:.1%} (limit {failures['max_failure_rate']:.1%}) → {failures['level']}"
        ),
        "- Unusable outputs are excluded from every agreement statistic above.", "",
    ])
    md.extend(_render_slices_and_verbosity(report))
    md.extend(["", "## Cost & latency ledger"])
    md.extend(f"- {k2}: {v}" for k2, v in report["cost_ledger"].items())
    md.extend([
        "", f"## Disagreements ({report['disagreements_total']}) — first {len(ex)} for adjudication",
        "```json\n" + json.dumps(ex, indent=1) + "\n```",
        "\n> The evaluator is a model too — re-run this on fresh human batches after any model or rubric change.",
    ])
    return "\n".join(md)


def _cost_ledger(verdicts: Sequence[Verdict], config: ReportConfig) -> dict[str, int | float]:
    tokens_in = sum(v.tokens_in for v in verdicts)
    tokens_out = sum(v.tokens_out for v in verdicts)
    cost = tokens_in / 1000 * config.price_per_1k_in + tokens_out / 1000 * config.price_per_1k_out
    lat = [v.latency_ms for v in verdicts if v.latency_ms > 0]
    return {
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "usd_total": round(cost, 4),
        "usd_per_verdict": round(cost / len(verdicts), 6) if verdicts else 0,
        "p50_latency_ms": int(statistics.median(lat)) if lat else 0,
        "p95_latency_ms": int(sorted(lat)[int(len(lat) * 0.95)]) if lat else 0,
    }


def build_report_from_config(
    items: Sequence[Item],
    verdicts: Sequence[Verdict],
    config: ReportConfig,
) -> dict[str, Any]:
    """Compute calibration metrics and write results.json + report.md using ReportConfig."""
    cm, rows = confusion(items, verdicts)

    def _agreement(r: list[tuple[Item, Verdict]]) -> float:
        return sum(1 for it, v in r if it.human_label == v.label) / len(r)

    def _kappa(r: list[tuple[Item, Verdict]]) -> float:
        c: dict[tuple[str, str], int] = defaultdict(int)
        for it, v in r:
            c[(it.human_label, v.label)] += 1
        return cohens_kappa(c)

    agree_ci, kappa_ci = boot_ci(rows, _agreement), boot_ci(rows, _kappa)
    k = cohens_kappa(cm)
    tpr_good, tnr_bad = tpr_tnr(cm)
    n = len(rows)
    agree = _agreement(list(rows)) if n else float("nan")
    ex, all_dis = disagreement_examples(rows)
    failures = judge_output_failures([v.status for v in verdicts], config.max_failure_rate)
    verbosity = verbosity_probe(rows)
    domain_slices, difficulty_slices = slice_agreement(rows, "domain"), slice_agreement(rows, "difficulty")
    flagged_slices = _collect_flagged_slices(domain_slices, difficulty_slices, config.min_slice_agreement)

    report: dict[str, Any] = {
        "schema": SCHEMA_RESULTS,
        "judge": config.judge_name,
        "model": config.model,
        "n_items": len(items),
        "n_scored": n,
        "overall_agreement": round(agree, 4),
        "cohens_kappa": round(k, 4),
        "agreement_ci95": list(agree_ci),
        "kappa_ci95": list(kappa_ci),
        "confusion": {
            f"{a}->{b}": cm.get((a, b), 0)
            for (a, b) in [("good", "good"), ("good", "bad"), ("bad", "good"), ("bad", "bad")]
        },
        "tpr_on_good": round(tpr_good, 4),
        "tnr_on_bad": round(tnr_bad, 4),
        "judge_output_failures": failures,
        "min_slice_agreement": config.min_slice_agreement,
        "flagged_slices": flagged_slices,
        "slice_agreement_domain": domain_slices,
        "slice_agreement_difficulty": difficulty_slices,
        "verbosity_probe": verbosity,
        "cost_ledger": _cost_ledger(verdicts, config),
        "disagreements_total": len(all_dis),
        "disagreement_examples": ex,
        "findings": _build_findings(failures, flagged_slices, verbosity),
    }
    os.makedirs(config.outdir, exist_ok=True)
    saved = write_json(os.path.join(config.outdir, "results.json"), report)
    raw_view = {**report, "overall_agreement": agree, "cohens_kappa": k, "tpr_on_good": tpr_good, "tnr_on_bad": tnr_bad}
    with open(os.path.join(config.outdir, "report.md"), "w", encoding="utf-8") as f:
        f.write(render_report_md(raw_view, saved))
    return saved


def build_report(
    items: Sequence[Item],
    verdicts: Sequence[Verdict],
    judge_name: str,
    model: str,
    price_per_1k_in: float,
    price_per_1k_out: float,
    outdir: str | os.PathLike[str],
    min_slice_agreement: float = 0.85,
    max_failure_rate: float = DEFAULT_MAX_FAILURE_RATE,
) -> dict[str, Any]:
    """Backwards-compatible entry point delegating to build_report_from_config."""
    cfg = ReportConfig(
        judge_name=judge_name,
        model=model,
        price_per_1k_in=price_per_1k_in,
        price_per_1k_out=price_per_1k_out,
        outdir=outdir,
        min_slice_agreement=min_slice_agreement,
        max_failure_rate=max_failure_rate,
    )
    return build_report_from_config(items, verdicts, cfg)


# ---------------- run-to-run regression diff ----------------
def _opt_delta(cand: Any, base: Any, digits: int = 4) -> float | None:
    if isinstance(cand, (int, float)) and isinstance(base, (int, float)):
        return round(float(cand) - float(base), digits)
    return None


def _slice_key(entry: Mapping[str, Any]) -> tuple[str, str]:
    return (str(entry["axis"]), str(entry["slice"]))


def _run_summary(run: Mapping[str, Any]) -> dict[str, Any]:
    cost = run.get("cost_ledger") or {}
    return {
        "judge": run.get("judge"),
        "model": run.get("model"),
        "overall_agreement": run.get("overall_agreement"),
        "cohens_kappa": run.get("cohens_kappa"),
        "usd_total": cost.get("usd_total"),
        "usd_per_verdict": cost.get("usd_per_verdict"),
    }


def _diff_findings(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    d_kappa: float | None,
    newly_degraded: Sequence[Mapping[str, Any]],
    max_kappa_drop: float,
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    if d_kappa is not None and d_kappa < -max_kappa_drop:
        findings.append(
            {
                "code": "KAPPA-REGRESSION",
                "level": "DEFECT",
                "detail": (
                    f"Cohen's κ dropped by {abs(d_kappa):.4f} "
                    f"(from {baseline.get('cohens_kappa')} to {candidate.get('cohens_kappa')}), "
                    f"exceeding max_kappa_drop={max_kappa_drop}"
                ),
            }
        )
    for s in newly_degraded:
        findings.append(
            {
                "code": "SLICE-REGRESSION",
                "level": "WARN",
                "detail": f"{s['axis']} slice '{s['slice']}' newly degraded (agreement={s['agreement']}, n={s['n']})",
            }
        )
    return findings


def compare_runs(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    max_kappa_drop: float = DEFAULT_MAX_KAPPA_DROP,
) -> dict[str, Any]:
    """Compare two binary calibration results.json payloads for regressions."""
    if max_kappa_drop < 0:
        raise ValueError("max_kappa_drop must be >= 0")

    base_summary, cand_summary = _run_summary(baseline), _run_summary(candidate)
    d_kappa = _opt_delta(cand_summary["cohens_kappa"], base_summary["cohens_kappa"])
    delta = {
        "agreement": _opt_delta(cand_summary["overall_agreement"], base_summary["overall_agreement"]),
        "cohens_kappa": d_kappa,
        "tpr_on_good": _opt_delta(candidate.get("tpr_on_good"), baseline.get("tpr_on_good")),
        "tnr_on_bad": _opt_delta(candidate.get("tnr_on_bad"), baseline.get("tnr_on_bad")),
        "usd_total": _opt_delta(cand_summary["usd_total"], base_summary["usd_total"], 4),
        "usd_per_verdict": _opt_delta(cand_summary["usd_per_verdict"], base_summary["usd_per_verdict"], 6),
    }

    base_flagged = {_slice_key(s): dict(s) for s in baseline.get("flagged_slices") or []}
    cand_flagged = {_slice_key(s): dict(s) for s in candidate.get("flagged_slices") or []}
    newly_degraded = [cand_flagged[k] for k in sorted(cand_flagged.keys() - base_flagged.keys())]
    resolved = [base_flagged[k] for k in sorted(base_flagged.keys() - cand_flagged.keys())]
    persistent = [cand_flagged[k] for k in sorted(cand_flagged.keys() & base_flagged.keys())]

    findings = _diff_findings(baseline, candidate, d_kappa, newly_degraded, max_kappa_drop)
    has_regression = any(f["level"] in GATE_LEVELS for f in findings)
    improved = not has_regression and ((d_kappa is not None and d_kappa > 0) or bool(resolved))
    verdict = "REGRESSED" if has_regression else ("IMPROVED" if improved else "UNCHANGED")

    return {
        "schema": SCHEMA_DIFF,
        "verdict": verdict,
        "max_kappa_drop": max_kappa_drop,
        "baseline": base_summary,
        "candidate": cand_summary,
        "delta": delta,
        "newly_degraded_slices": newly_degraded,
        "resolved_slices": resolved,
        "persistent_degraded_slices": persistent,
        "findings": findings,
    }


def render_diff_md(diff: Mapping[str, Any]) -> str:
    """Render a run-to-run regression diff report as Markdown."""
    d = diff["delta"]
    b, c = diff["baseline"], diff["candidate"]
    md = [
        f"# Judge calibration diff — {diff['verdict']}",
        "",
        "| metric | baseline | candidate | delta |",
        "|---|---|---|---|",
        f"| overall_agreement | {_fmt(b['overall_agreement'], '')} | {_fmt(c['overall_agreement'], '')} | {_fmt(d['agreement'], '+.4f')} |",
        f"| cohens_kappa | {_fmt(b['cohens_kappa'], '')} | {_fmt(c['cohens_kappa'], '')} | {_fmt(d['cohens_kappa'], '+.4f')} |",
        f"| usd_total | {_fmt(b['usd_total'], '')} | {_fmt(c['usd_total'], '')} | {_fmt(d['usd_total'], '+.4f')} |",
        f"| usd_per_verdict | {_fmt(b['usd_per_verdict'], '')} | {_fmt(c['usd_per_verdict'], '')} | {_fmt(d['usd_per_verdict'], '+.6f')} |",
        "",
        "## Newly degraded slices",
    ]
    if diff["newly_degraded_slices"]:
        for s in diff["newly_degraded_slices"]:
            md.append(f"- {s['axis']} / {s['slice']}: agreement={s['agreement']} (n={s['n']})")
    else:
        md.append("- none")
    md.extend(["", "## Findings"])
    if diff["findings"]:
        for f_ in diff["findings"]:
            md.append(f"- **{f_['level']}** `{f_['code']}`: {f_['detail']}")
    else:
        md.append("- none")
    return "\n".join(md)


def _load_run_json(path: str | os.PathLike[str], label: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or "cohens_kappa" not in data:
        raise ValueError(f"{label} file {path} is not a valid judgemeter results.json object")
    return data


def run_diff_mode(
    baseline_path: str | os.PathLike[str],
    candidate_path: str | os.PathLike[str],
    outdir: str | os.PathLike[str],
    *,
    max_kappa_drop: float = DEFAULT_MAX_KAPPA_DROP,
) -> dict[str, Any]:
    """Load two results.json files, compare them, and write diff_results.json + diff_report.md."""
    base = _load_run_json(baseline_path, "baseline")
    cand = _load_run_json(candidate_path, "candidate")
    diff = compare_runs(base, cand, max_kappa_drop=max_kappa_drop)
    os.makedirs(outdir, exist_ok=True)
    saved = write_json(os.path.join(outdir, "diff_results.json"), diff)
    with open(os.path.join(outdir, "diff_report.md"), "w", encoding="utf-8") as f:
        f.write(render_diff_md(saved))
    return saved
