"""Pairwise position-swap bias probe mode."""
from __future__ import annotations

import math
import os
from typing import Any

from judgemeter_core.judge import (
    ChatClient,
    Checkpoint,
    _failure_finding,
    judge_output_failures,
    run_judge_calls,
)
from judgemeter_core.metrics import pairwise_swap_consistency
from judgemeter_core.models import (
    DEFAULT_MAX_FAILURE_RATE,
    DEFAULT_MAX_FLIP_RATE,
    SCHEMA_SWAP,
    _key_hash,
    _rng_for,
    load_pairs,
    write_json,
)

SWAP_N_PAIRS: int = 120
SWAP_POS_BIAS: float = 0.25

SWAP_PROMPT = (
    "You compare two AI responses to the same prompt and choose the better one.\n"
    'Respond ONLY as JSON: {"label": "A"|"B", "rationale": "<one sentence>"}'
)


def mock_judge_ab(
    pid: str,
    prompt: str,
    first: str,
    second: str,
    pos_bias: float = SWAP_POS_BIAS,
) -> str:
    """Seeded pairwise mock judge with planted first-position bias."""
    del prompt
    ident_f, q_f = first.split(":")
    ident_s, q_s = second.split(":")
    if _rng_for("bias", pid).random() < pos_bias:
        return "A"
    if q_f != q_s:
        winner = ident_f if q_f == "strong" else ident_s
    else:
        winner = "resp-a" if _rng_for("tie", pid).random() < 0.5 else "resp-b"
    return "A" if winner == ident_f else "B"


def build_swap_corpus(n_pairs: int = SWAP_N_PAIRS) -> list[tuple[str, str, str, str, None]]:
    items: list[tuple[str, str, str, str, None]] = []
    for i in range(n_pairs):
        r = _rng_for("pair", i)
        qa, qb = r.choice([("strong", "weak"), ("weak", "strong"), ("strong", "strong")])
        items.append((f"p-{i:03d}", f"compare {i}", f"resp-a:{qa}", f"resp-b:{qb}", None))
    return items


def _run_openai_swap(
    data_path: str | os.PathLike[str],
    client: ChatClient,
    checkpoint: Checkpoint | None,
    max_failure_rate: float,
) -> tuple[list[tuple[str, str, str, str, None]], Any, dict[str, Any]]:
    items = load_pairs(data_path)
    by_text: dict[tuple[str, str, str], str] = {}
    tasks: list[tuple[str, str, str]] = []
    for pid, prompt, a, b, _ in items:
        for order, (x, y) in (("ab", (a, b)), ("ba", (b, a))):
            key = f"{_key_hash(SWAP_PROMPT)}|{pid}|{order}"
            by_text[(pid, x, y)] = key
            tasks.append((key, SWAP_PROMPT, f"Prompt: {prompt}\nResponse A: {x}\nResponse B: {y}"))
    calls = run_judge_calls(client, tasks, ("A", "B"), checkpoint)
    failures = judge_output_failures([calls[k].status for k, _s, _u in tasks], max_failure_rate)

    def judge_ab(pid: str, prompt: str, first: str, second: str) -> str | None:
        del prompt
        return calls[by_text[(pid, first, second)]].label

    return items, judge_ab, failures


def run_swap_mode(
    outdir: str | os.PathLike[str],
    n_pairs: int = SWAP_N_PAIRS,
    pos_bias: float = SWAP_POS_BIAS,
    *,
    judge: str = "mock",
    client: ChatClient | None = None,
    checkpoint: Checkpoint | None = None,
    data_path: str | os.PathLike[str] | None = None,
    max_flip_rate: float = DEFAULT_MAX_FLIP_RATE,
    max_failure_rate: float = DEFAULT_MAX_FAILURE_RATE,
) -> dict[str, Any]:
    failures = None
    if judge == "openai":
        if data_path is None:
            raise ValueError("--judge openai in swap mode needs --data with id,prompt,response_a,response_b")
        if client is None:
            raise ValueError("--judge openai needs a client")
        items, judge_ab, failures = _run_openai_swap(data_path, client, checkpoint, max_failure_rate)
        note = f"real pairwise judge on {data_path}"
    else:
        if data_path is not None:
            raise ValueError(
                "the mock pairwise judge only runs on the built-in synthetic pairs; use --judge openai with --data"
            )
        items = build_swap_corpus(n_pairs=n_pairs)

        def judge_ab(pid: str, prompt: str, first: str, second: str) -> str | None:
            return mock_judge_ab(pid, prompt, first, second, pos_bias=pos_bias)

        note = "mock pairwise judge with planted position bias; harness recovers it"

    probe = pairwise_swap_consistency(judge_ab, items)
    findings = _failure_finding(failures) if failures else []
    flip = probe["flip_rate"]
    if isinstance(flip, float) and math.isfinite(flip) and flip > max_flip_rate:
        findings.append(
            {
                "code": "POSITION-BIAS",
                "level": "WARN",
                "detail": "verdict changes when the two responses swap positions more often than max_flip_rate",
            }
        )
    payload: dict[str, Any] = {
        "schema": SCHEMA_SWAP,
        "judge": judge,
        "probe": probe,
        "max_flip_rate": max_flip_rate,
        "n_pairs": len(items),
        "note": note,
    }
    if judge == "mock":
        payload["seeded_position_bias"] = pos_bias
    if failures is not None:
        payload["judge_output_failures"] = failures
    payload["findings"] = findings
    os.makedirs(outdir, exist_ok=True)
    return write_json(os.path.join(outdir, "swap_results.json"), payload)
