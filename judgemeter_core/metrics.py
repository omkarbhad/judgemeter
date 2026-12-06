"""Calibration metrics, bias probes, bootstrap CIs, and optimal budget allocation."""
from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict
from typing import Any, Callable, Sequence

from judgemeter_core.models import Item, Verdict

VERBOSITY_MIN_GAP: float = 0.15
VERBOSITY_MIN_N: int = 10


def _clip(x: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, x))


def confusion(
    items: Sequence[Item], verdicts: Sequence[Verdict]
) -> tuple[dict[tuple[str, str], int], list[tuple[Item, Verdict]]]:
    """Confusion counts over items whose verdict is usable (status 'ok')."""
    vmap: dict[str, Verdict] = {}
    for v in verdicts:
        if v.id in vmap:
            raise ValueError(f"duplicate verdict for id {v.id!r}")
        vmap[v.id] = v
    cm: dict[tuple[str, str], int] = defaultdict(int)
    rows: list[tuple[Item, Verdict]] = []
    for it in items:
        v = vmap.get(it.id)
        if v is None:
            raise ValueError(f"no verdict for item {it.id!r}")
        if v.status != "ok":
            continue
        cm[(it.human_label, v.label)] += 1
        rows.append((it, v))
    return cm, rows


def cohens_kappa(cm: dict[tuple[str, str], int]) -> float:
    n = sum(cm.values())
    if n == 0:
        return float("nan")
    po_val = sum(cm.get((lbl, lbl), 0) for lbl in ("good", "bad")) / n
    row: dict[str, int] = defaultdict(int)
    col: dict[str, int] = defaultdict(int)
    for (a, b), k in cm.items():
        row[a] += k
        col[b] += k
    pe = sum(row[a] * col[a] for a in ("good", "bad")) / (n * n)
    return (po_val - pe) / (1 - pe) if pe < 1 else 1.0


def tpr_tnr(cm: dict[tuple[str, str], int]) -> tuple[float, float]:
    tp = cm.get(("good", "good"), 0)
    fn = cm.get(("good", "bad"), 0)
    tn = cm.get(("bad", "bad"), 0)
    fp = cm.get(("bad", "good"), 0)
    return (
        tp / (tp + fn) if tp + fn else float("nan"),  # recall on GOOD
        tn / (tn + fp) if tn + fp else float("nan"),  # TNR on BAD (false-pass guard)
    )


def slice_agreement(
    rows: Sequence[tuple[Item, Verdict]], key: str
) -> dict[str, dict[str, int | float]]:
    buckets: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for it, v in rows:
        b = buckets[getattr(it, key)]
        b[1] += 1
        if it.human_label == v.label:
            b[0] += 1
    return {k: {"n": n, "agreement": a / n} for k, (a, n) in sorted(buckets.items())}


def verbosity_probe(
    rows: Sequence[tuple[Item, Verdict]],
    min_gap: float = VERBOSITY_MIN_GAP,
    min_n: int = VERBOSITY_MIN_N,
) -> dict[str, Any]:
    """Does response length move the judge's pass rate *within* each human-label stratum?

    Comparing lengths by verdict alone is confounded whenever length correlates with
    the true label. Here items are first split by human label; inside each stratum the
    judge's pass rate ("good" verdicts) on the longer half is compared with the shorter
    half (split at the stratum's median length). A gap of at least `min_gap` in any
    stratum with at least `min_n` items per half is a WARN.
    """
    strata: dict[str, dict[str, Any]] = {}
    gaps: list[float] = []
    for label in ("good", "bad"):
        sub = [(len(it.response), v.label == "good") for it, v in rows if it.human_label == label]
        entry: dict[str, Any] = {
            "n": len(sub),
            "length_cut": None,
            "n_long": 0,
            "n_short": 0,
            "judge_pass_rate_long": None,
            "judge_pass_rate_short": None,
            "pass_rate_gap_long_minus_short": None,
        }
        if sub:
            cut = statistics.median(length for length, _ in sub)
            long_ = [p for length, p in sub if length > cut]
            short = [p for length, p in sub if length <= cut]
            entry["length_cut"] = cut
            entry["n_long"], entry["n_short"] = len(long_), len(short)
            if long_:
                entry["judge_pass_rate_long"] = round(sum(long_) / len(long_), 4)
            if short:
                entry["judge_pass_rate_short"] = round(sum(short) / len(short), 4)
            if len(long_) >= min_n and len(short) >= min_n:
                gap = sum(long_) / len(long_) - sum(short) / len(short)
                entry["pass_rate_gap_long_minus_short"] = round(gap, 4)
                gaps.append(abs(gap))
        strata[f"human_{label}"] = entry
    max_gap = round(max(gaps), 4) if gaps else None
    flag = "insufficient-data" if max_gap is None else ("WARN" if max_gap >= min_gap else "ok")
    return {
        "method": "judge pass rate, longer vs shorter half, within each human-label stratum",
        "min_gap": min_gap,
        "min_n_per_half": min_n,
        "strata": strata,
        "max_abs_gap": max_gap,
        "flag": flag,
    }


def _validate_rates(p_obs: float, tpr: float, tnr: float) -> float:
    if not (0.0 <= p_obs <= 1.0):
        raise ValueError("p_obs must be in [0, 1]")
    if not (0.0 <= tpr <= 1.0):
        raise ValueError("tpr must be in [0, 1]")
    if not (0.0 <= tnr <= 1.0):
        raise ValueError("tnr must be in [0, 1]")
    denom = tnr + tpr - 1.0
    if denom <= 0.0:
        raise ValueError("tpr + tnr must exceed 1.0 for Rogan-Gladen adjustment")
    return denom


def _validate_positive_int(val: Any, name: str, minimum: int = 1) -> None:
    if not isinstance(val, int) or isinstance(val, bool) or val < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


# Rogan-Gladen bias-adjusted estimator + confidence interval from
# Lee et al. (2025), "How to Correctly Report LLM-as-a-Judge Evaluations" (arXiv:2511.21140),
# implemented here with the Python standard library only.
def bias_adjusted_rate(
    p_obs: float,
    tpr: float,
    tnr: float,
    n_test: int,
    m0: int,
    m1: int,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Compute Lee et al. (2025) Rogan-Gladen bias-adjusted positive rate and (1-alpha) CI."""
    denom = _validate_rates(p_obs, tpr, tnr)
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    _validate_positive_int(n_test, "n_test")
    _validate_positive_int(m0, "m0")
    _validate_positive_int(m1, "m1")

    point = _clip((p_obs + tnr - 1.0) / denom)
    z = statistics.NormalDist().inv_cdf(1.0 - alpha / 2.0)
    p_s = (n_test * p_obs + (z**2) / 2.0) / (n_test + z**2)
    q0_s = (m0 * tnr + 1.0) / (m0 + 2.0)
    q1_s = (m1 * tpr + 1.0) / (m1 + 2.0)
    n_s, m0_s, m1_s = n_test + z**2, m0 + 2.0, m1 + 2.0
    denom_s = q0_s + q1_s - 1.0
    if denom_s <= 0.0:
        ci_low, ci_high = 0.0, 1.0
    else:
        th = (p_s + q0_s - 1.0) / denom_s
        dth = 2.0 * (z**2) * (
            -(1.0 - th) * q0_s * (1.0 - q0_s) / m0_s + th * q1_s * (1.0 - q1_s) / m1_s
        )
        se = (
            math.sqrt(
                p_s * (1.0 - p_s) / n_s
                + ((1.0 - th) ** 2) * q0_s * (1.0 - q0_s) / m0_s
                + (th**2) * q1_s * (1.0 - q1_s) / m1_s
            )
            / denom_s
        )
        ci_low, ci_high = _clip(th + dth - z * se), _clip(th + dth + z * se)
    return {
        "point": round(point, 4),
        "ci_low": round(ci_low, 4),
        "ci_high": round(ci_high, 4),
        "alpha": alpha,
    }


def optimal_calibration_allocation(
    p_obs: float,
    tpr: float,
    tnr: float,
    budget: int,
) -> dict[str, int | float]:
    """Neyman-optimal (m_pos, m_neg) split minimizing Rogan-Gladen calibration variance.

    Given an observed positive rate `p_obs`, judge sensitivity (`tpr`) and specificity (`tnr`),
    and a human-labeling budget `budget` (>= 2), minimizes:
        theta^2 * tpr * (1 - tpr) / m_pos + (1 - theta)^2 * tnr * (1 - tnr) / m_neg
    subject to m_pos + m_neg == budget, with at least 1 label allocated to each class.
    """
    denom = _validate_rates(p_obs, tpr, tnr)
    _validate_positive_int(budget, "budget", minimum=2)

    theta = _clip((p_obs + tnr - 1.0) / denom)
    w_pos_raw = theta * math.sqrt(tpr * (1.0 - tpr))
    w_neg_raw = (1.0 - theta) * math.sqrt(tnr * (1.0 - tnr))
    total_w = w_pos_raw + w_neg_raw
    w_pos = (w_pos_raw / total_w) if total_w > 0.0 else 0.5

    m_pos = max(1, min(budget - 1, round(budget * w_pos)))
    m_neg = budget - m_pos
    return {
        "m_pos": m_pos,
        "m_neg": m_neg,
        "budget": budget,
        "theta_est": round(theta, 4),
        "share_pos": round(m_pos / budget, 4),
        "share_neg": round(m_neg / budget, 4),
        "theoretical_share_pos": round(w_pos, 4),
    }


# Position-swap consistency (pairwise). Concept from the position-bias literature, e.g.
# Shi et al., "Judging the Judges: A Systematic Study of Position Bias in LLM-as-a-Judge"
# (arXiv:2406.07791).
def pairwise_swap_consistency(
    judge_ab: Callable[[str, str, str, str], str | None],
    items_ab: Sequence[tuple[str, str, str, str, Any]],
) -> dict[str, float | int]:
    """For pairwise judges: score (A,B) then (B,A); consistency = 1 - flip-rate."""
    agree = flips = excluded = 0
    for pid, prompt, a, b, _pref in items_ab:
        f1 = judge_ab(pid, prompt, a, b)
        f2 = judge_ab(pid, prompt, b, a)
        if f1 not in ("A", "B") or f2 not in ("A", "B"):
            excluded += 1
            continue
        f2_real = "A" if f2 == "B" else "B"
        if f1 == f2_real:
            agree += 1
        else:
            flips += 1
    n = agree + flips
    return {
        "position_consistency": round(agree / n, 4) if n else float("nan"),
        "flip_rate": round(flips / n, 4) if n else float("nan"),
        "n": n,
        "n_excluded": excluded,
    }


def boot_ci(
    rows: Sequence[tuple[Item, Verdict]],
    stat: Callable[[list[tuple[Item, Verdict]]], float],
    B: int = 2000,
    seed: int = 11,
) -> tuple[float, float]:
    """Percentile bootstrap CI. Resamples where `stat` raises ZeroDivisionError or
    returns NaN are dropped, so percentiles index the values actually collected."""
    rng = random.Random(seed)
    n = len(rows)
    if n == 0:
        return float("nan"), float("nan")
    vals: list[float] = []
    for _ in range(B):
        s = [rows[rng.randrange(n)] for _ in range(n)]
        try:
            v = stat(s)
        except ZeroDivisionError:
            continue
        if isinstance(v, float) and math.isnan(v):
            continue
        vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    vals.sort()
    m = len(vals)
    lo = vals[min(m - 1, int(m * 0.025))]
    hi = vals[min(m - 1, int(m * 0.975))]
    return round(lo, 4), round(hi, 4)
