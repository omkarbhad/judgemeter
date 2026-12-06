"""Command-line interface and mode dispatch for judgemeter."""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.parse
from typing import Any, Mapping, Sequence

from judgemeter_core.criterion import load_rubric, run_criterion_mode
from judgemeter_core.judge import (
    ChatClient,
    Checkpoint,
    JudgeError,
    Transport,
    is_local_base_url,
    judge_mock,
    judge_openai_items,
    load_api_key,
    urllib_transport,
)
from judgemeter_core.models import (
    DEFAULT_MAX_FAILURE_RATE,
    DEFAULT_MAX_FLIP_RATE,
    DEFAULT_MAX_KAPPA_DROP,
    EXIT_ERROR,
    EXIT_GATE,
    EXIT_OK,
    GATE_LEVELS,
    JudgeConfig,
    ReportConfig,
    load_items,
)
from judgemeter_core.report import build_report_from_config, run_diff_mode
from judgemeter_core.swap import SWAP_N_PAIRS, SWAP_POS_BIAS, run_swap_mode

EXIT_CODES_EPILOG = """exit codes:
  0  passed
  1  input or runtime error (invalid CSV, missing API key, judge endpoint failure)
  2  usage error (bad or conflicting command-line arguments)
  3  gate tripped: --fail-on-warning and at least one WARN or DEFECT finding
"""


def _add_judge_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--judge", default="mock", choices=["mock", "openai"])
    ap.add_argument("--model", default=None, help="model name (required with --judge openai)")
    ap.add_argument(
        "--base-url",
        default=os.environ.get("JUDGEMETER_BASE_URL", "https://api.openai.com/v1"),
        help="OpenAI-compatible base URL; a localhost URL needs no API key",
    )
    ap.add_argument(
        "--checkpoint",
        default=None,
        help="JSONL file for judge-call checkpoints (default: <out>/checkpoint_<mode>.jsonl); "
        "an existing file is resumed",
    )
    ap.add_argument(
        "--max-attempts",
        type=int,
        default=6,
        help="attempts per judge call on HTTP 429/5xx or network errors (default: 6)",
    )
    ap.add_argument(
        "--max-failure-rate",
        type=float,
        default=DEFAULT_MAX_FAILURE_RATE,
        help="unparseable/invalid judge outputs above this rate are a DEFECT (default: 0.05)",
    )
    ap.add_argument(
        "--price-in",
        type=float,
        default=0.6,
        help="USD per 1M input tokens (divided by 1000 internally for per-1k rate)",
    )
    ap.add_argument(
        "--price-out",
        type=float,
        default=2.4,
        help="USD per 1M output tokens (divided by 1000 internally for per-1k rate)",
    )


def _add_mode_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument(
        "--min-slice-agreement",
        type=float,
        default=0.85,
        help="minimum acceptable per-slice agreement before flagging ⚠️ (default: 0.85)",
    )
    ap.add_argument(
        "--fail-on-warning",
        action="store_true",
        help="exit with code 3 when any WARN or DEFECT finding is reported (all modes)",
    )
    ap.add_argument(
        "--rewrite",
        action="store_true",
        help="in criterion mode, also re-score with the rewritten rubric (v2)",
    )
    ap.add_argument("--rubric", default=None, help="criterion mode: JSON criterion -> rubric text (v1)")
    ap.add_argument("--rubric-v2", default=None, help="criterion mode with --rewrite: JSON rubric for v2")
    ap.add_argument(
        "--n-pairs",
        type=int,
        default=SWAP_N_PAIRS,
        help="in swap mode, number of synthetic pairs to evaluate (default: 120)",
    )
    ap.add_argument(
        "--pos-bias",
        type=float,
        default=SWAP_POS_BIAS,
        help="in swap mode, planted first-position bias for the mock pairwise judge",
    )
    ap.add_argument(
        "--max-flip-rate",
        type=float,
        default=DEFAULT_MAX_FLIP_RATE,
        help="in swap mode, flip rates above this are a WARN (default: 0.10)",
    )
    ap.add_argument("--baseline", default=None, help="diff mode: baseline results.json path")
    ap.add_argument("--candidate", default=None, help="diff mode: candidate results.json path")
    ap.add_argument(
        "--max-kappa-drop",
        type=float,
        default=DEFAULT_MAX_KAPPA_DROP,
        help="diff mode: Cohen's κ drop larger than this is a DEFECT (default: 0.05)",
    )
    ap.add_argument("--out", default="out", help="output directory (default: out)")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="judgemeter",
        description="Calibrate an LLM-as-a-judge against held-out human labels.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=EXIT_CODES_EPILOG,
    )
    ap.add_argument(
        "--mode",
        default="binary",
        choices=["binary", "criterion", "swap", "diff"],
        help="calibration mode (default: binary)",
    )
    ap.add_argument(
        "--data",
        default=None,
        help=(
            "input CSV: required in binary mode; criterion mode: per-criterion CSV "
            "(with prompt,response columns for --judge openai); swap mode: pairs CSV "
            "(id,prompt,response_a,response_b), required for --judge openai"
        ),
    )
    _add_judge_args(ap)
    _add_mode_args(ap)
    return ap


def _validate_args(ap: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Reject argument combinations that would otherwise be silently ignored."""
    if args.mode == "diff":
        if not args.baseline or not args.candidate:
            ap.error("--baseline and --candidate are required in diff mode")
        if args.data or args.judge == "openai":
            ap.error("--mode diff compares two results.json files; do not pass --data or --judge openai")
        if args.max_kappa_drop < 0:
            ap.error("--max-kappa-drop must be >= 0")
    elif args.baseline or args.candidate:
        ap.error("--baseline and --candidate only apply to --mode diff")

    if args.judge == "openai":
        if not args.model:
            ap.error("--model is required when --judge openai")
        scheme = urllib.parse.urlsplit(args.base_url).scheme
        if scheme not in ("http", "https"):
            ap.error("--base-url must be an http(s) URL")
        if scheme != "https" and not is_local_base_url(args.base_url):
            ap.error("--base-url must use https unless it points at localhost")
        if args.max_attempts < 1:
            ap.error("--max-attempts must be >= 1")
    if args.mode == "binary" and not args.data:
        ap.error("--data is required in binary mode")
    if args.mode != "criterion" and (args.rewrite or args.rubric or args.rubric_v2):
        ap.error("--rewrite, --rubric and --rubric-v2 only apply to --mode criterion")
    if args.rubric_v2 and not args.rewrite:
        ap.error("--rubric-v2 needs --rewrite")
    if args.mode == "criterion":
        if args.judge == "openai" and not args.data:
            ap.error("--judge openai in criterion mode needs --data with prompt and response columns")
        if args.judge == "mock" and args.data and (args.rewrite or args.rubric):
            ap.error("with --judge mock and --data the CSV judge labels are fixed; --rewrite/--rubric need --judge openai")
    if args.mode == "swap":
        if args.judge == "openai" and not args.data:
            ap.error("--judge openai in swap mode needs --data with id,prompt,response_a,response_b")
        if args.judge == "mock" and args.data:
            ap.error("the mock pairwise judge only runs on built-in synthetic pairs; use --judge openai with --data")


def _gate(args: argparse.Namespace, findings: Sequence[Mapping[str, Any]]) -> int:
    tripped = [f for f in findings if f.get("level") in GATE_LEVELS]
    if args.fail_on_warning and tripped:
        codes = ", ".join(sorted({str(f["code"]) for f in tripped}))
        print(f"gate: {len(tripped)} WARN/DEFECT finding(s): {codes}", file=sys.stderr)
        return EXIT_GATE
    return EXIT_OK


def _setup_openai_client(
    args: argparse.Namespace, transport: Transport
) -> tuple[ChatClient | None, Checkpoint | None, int | None]:
    if args.judge != "openai":
        return None, None, None
    key = load_api_key()
    if not key and not is_local_base_url(args.base_url):
        print(
            "error: API key not found; create ~/.config/judgemeter_api_key or set "
            "JUDGEMETER_API_KEY (not needed for a localhost --base-url)",
            file=sys.stderr,
        )
        return None, None, EXIT_ERROR
    cfg = JudgeConfig(
        model=args.model,
        base_url=args.base_url,
        api_key=key,
        max_attempts=args.max_attempts,
    )
    ckpt_path = args.checkpoint or os.path.join(args.out, f"checkpoint_{args.mode}.jsonl")
    client = ChatClient.from_config(cfg, transport=transport)
    checkpoint = Checkpoint(
        ckpt_path, {"mode": args.mode, "model": args.model, "base_url": args.base_url}
    )
    return client, checkpoint, None


def _run_criterion_cli(
    args: argparse.Namespace, client: ChatClient | None, checkpoint: Checkpoint | None
) -> list[dict[str, Any]]:
    result = run_criterion_mode(
        outdir=args.out,
        rewrite=args.rewrite,
        data_path=args.data,
        judge=args.judge,
        client=client,
        checkpoint=checkpoint,
        rubric_v1=load_rubric(args.rubric) if args.rubric else None,
        rubric_v2=load_rubric(args.rubric_v2) if args.rubric_v2 else None,
        max_failure_rate=args.max_failure_rate,
    )
    summary = {
        c: {
            "kappa": d["judge_vs_human"]["kappa"],
            "pabak": d["judge_vs_human"]["pabak"],
            "ac1": d["judge_vs_human"]["gwet_ac1"],
            "ceiling_kappa": d["human_human_ceiling"]["kappa"],
            "flag": d["flag"],
        }
        for c, d in result["rubric_v1"].items()
    }
    print(json.dumps(summary, indent=1))
    if "rubric_v2" in result:
        print("after rewrite:", json.dumps({c: d["flag"] for c, d in result["rubric_v2"].items()}))
    print(f"report -> {args.out}/criterion_report.md")
    return result["findings"]


def _run_binary_cli(
    args: argparse.Namespace, client: ChatClient | None, checkpoint: Checkpoint | None
) -> list[dict[str, Any]]:
    items = load_items(args.data)
    if client is None:
        verdicts = [judge_mock(it) for it in items]
        pin = pout = 0.0
    else:
        verdicts = judge_openai_items(items, client, checkpoint)
        pin = args.price_in / 1000.0
        pout = args.price_out / 1000.0
    rep = build_report_from_config(
        items,
        verdicts,
        ReportConfig(
            judge_name=args.judge,
            model=args.model or "",
            price_per_1k_in=pin,
            price_per_1k_out=pout,
            outdir=args.out,
            min_slice_agreement=args.min_slice_agreement,
            max_failure_rate=args.max_failure_rate,
        ),
    )
    print(
        json.dumps(
            {
                k: rep[k]
                for k in (
                    "n_items", "n_scored", "overall_agreement", "cohens_kappa",
                    "tpr_on_good", "tnr_on_bad", "disagreements_total",
                )
            },
            indent=1,
        )
    )
    print(f"report -> {args.out}/report.md")
    return rep["findings"]


def _dispatch_mode(
    args: argparse.Namespace, client: ChatClient | None, checkpoint: Checkpoint | None
) -> list[dict[str, Any]]:
    if args.mode == "diff":
        diff = run_diff_mode(
            args.baseline, args.candidate, args.out, max_kappa_drop=args.max_kappa_drop
        )
        print(json.dumps({"verdict": diff["verdict"], "delta": diff["delta"]}, indent=1))
        print(f"report -> {args.out}/diff_report.md")
        return diff["findings"]
    if args.mode == "criterion":
        return _run_criterion_cli(args, client, checkpoint)
    if args.mode == "swap":
        payload = run_swap_mode(
            outdir=args.out,
            n_pairs=args.n_pairs,
            pos_bias=args.pos_bias,
            judge=args.judge,
            client=client,
            checkpoint=checkpoint,
            data_path=args.data,
            max_flip_rate=args.max_flip_rate,
            max_failure_rate=args.max_failure_rate,
        )
        print(json.dumps(payload["probe"], indent=1))
        print(f"wrote {args.out}/swap_results.json")
        return payload["findings"]
    return _run_binary_cli(args, client, checkpoint)


def main(argv: Sequence[str] | None = None, transport: Transport = urllib_transport) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    _validate_args(ap, args)

    checkpoint: Checkpoint | None = None
    try:
        client, checkpoint, err_code = _setup_openai_client(args, transport)
        if err_code is not None:
            return err_code
        findings = _dispatch_mode(args, client, checkpoint)
    except JudgeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        if checkpoint is not None:
            print(
                f"completed judge calls are saved in {checkpoint.path}; re-run the same command to resume",
                file=sys.stderr,
            )
        return EXIT_ERROR
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    return _gate(args, findings)
