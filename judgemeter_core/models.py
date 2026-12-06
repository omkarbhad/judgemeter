"""Data models, schema constants, and CSV/JSON helpers for judgemeter."""
from __future__ import annotations

import csv
import json
import math
import os
import pathlib
import random
import zlib
from dataclasses import dataclass
from typing import Any, Sequence

# ---------------- schemas & constants ----------------
SCHEMA_RESULTS = "judgemeter.results/1"
SCHEMA_CRITERION = "judgemeter.criterion_results/1"
SCHEMA_SWAP = "judgemeter.swap_results/1"
SCHEMA_DIFF = "judgemeter.diff_results/1"

REQUIRED_COLUMNS: tuple[str, ...] = (
    "id",
    "domain",
    "difficulty",
    "prompt",
    "response",
    "human_label",
)
VALID_LABELS: frozenset[str] = frozenset({"good", "bad"})

CRITERION_REQUIRED_COLUMNS: tuple[str, ...] = (
    "item",
    "criterion",
    "human1",
    "human2",
    "judge",
)
VALID_CRITERION_LABELS: frozenset[str] = frozenset({"pass", "fail"})

PAIR_REQUIRED_COLUMNS: tuple[str, ...] = ("id", "prompt", "response_a", "response_b")

DEFAULT_API_KEY_PATH: pathlib.Path = pathlib.Path.home() / ".config" / "judgemeter_api_key"

# Exit codes. argparse already uses 2 for usage errors, so the gate gets its own code.
EXIT_OK = 0
EXIT_ERROR = 1   # input or runtime error
EXIT_USAGE = 2   # bad command line (argparse)
EXIT_GATE = 3    # --fail-on-warning and at least one WARN/DEFECT finding

GATE_LEVELS = ("WARN", "DEFECT")

DEFAULT_MAX_FAILURE_RATE: float = 0.05
DEFAULT_MAX_FLIP_RATE: float = 0.10
DEFAULT_MAX_KAPPA_DROP: float = 0.05

UNDEFINED_REASON = (
    "metric is undefined for this data (for example a 0/0 rate because a class, slice or "
    "sample is empty); written as null instead of NaN/Infinity"
)


# ---------------- dataclasses ----------------
@dataclass
class Item:
    id: str
    domain: str          # slice key
    difficulty: str      # slice key
    prompt: str
    response: str
    human_label: str     # "good" | "bad" (SME ground truth)
    reference: str = ""  # optional gold answer


@dataclass
class Verdict:
    id: str
    label: str           # judge label ("" when the judge output could not be used)
    rationale: str
    tokens_in: int
    tokens_out: int
    latency_ms: int
    status: str = "ok"   # "ok" | "unparseable" | "invalid_label"


@dataclass
class ChatResult:
    text: str
    tokens_in: int
    tokens_out: int
    latency_ms: int


@dataclass
class JudgeCall:
    label: str | None
    status: str
    rationale: str
    tokens_in: int
    tokens_out: int
    latency_ms: int


@dataclass
class JudgeConfig:
    """Configuration for an OpenAI-compatible judge client."""

    model: str
    base_url: str = "https://api.openai.com/v1"
    api_key: str | None = None
    max_attempts: int = 6
    base_delay: float = 1.0
    max_delay: float = 60.0
    timeout: float = 90.0


@dataclass
class ReportConfig:
    """Configuration for binary calibration report generation."""

    judge_name: str
    model: str = ""
    price_per_1k_in: float = 0.0
    price_per_1k_out: float = 0.0
    outdir: str | os.PathLike[str] = "out"
    min_slice_agreement: float = 0.85
    max_failure_rate: float = DEFAULT_MAX_FAILURE_RATE


# ---------------- shared helpers ----------------
def json_safe(obj: Any) -> tuple[Any, list[dict[str, str]]]:
    """Replace NaN/Infinity with None (JSON null); return the paths that were replaced."""
    undefined: list[dict[str, str]] = []

    def walk(x: Any, path: str) -> Any:
        if isinstance(x, float) and not math.isfinite(x):
            undefined.append({"path": path, "reason": UNDEFINED_REASON})
            return None
        if isinstance(x, dict):
            return {k: walk(v, f"{path}.{k}" if path else str(k)) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [walk(v, f"{path}[{i}]") for i, v in enumerate(x)]
        return x

    return walk(obj, ""), undefined


def write_json(path: str | os.PathLike[str], payload: dict[str, Any]) -> dict[str, Any]:
    """Write strict JSON (no NaN). Adds `undefined_metrics` listing every nulled value."""
    safe, undefined = json_safe(payload)
    safe["undefined_metrics"] = undefined
    text = json.dumps(safe, indent=1, allow_nan=False)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return safe


def _fmt(x: Any, spec: str) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return format(x, spec)


def _key_hash(text: str) -> str:
    return f"{zlib.crc32(text.encode('utf-8')):08x}"


def _rng_for(*key_parts: object) -> random.Random:
    h = zlib.crc32("|".join(str(k) for k in key_parts).encode("utf-8"))
    return random.Random(h)


def _open_csv(path: str | os.PathLike[str], required: Sequence[str], what: str) -> tuple[Any, csv.DictReader]:
    f = open(path, newline="", encoding="utf-8")
    reader = csv.DictReader(f)
    if not reader.fieldnames:
        f.close()
        raise ValueError(f"{what} is empty or missing header row: {path}")
    missing = [col for col in required if col not in reader.fieldnames]
    if missing:
        f.close()
        raise ValueError(f"{what} missing required columns: {', '.join(missing)}")
    return f, reader


def load_items(path: str | os.PathLike[str]) -> list[Item]:
    """Load and validate a binary calibration CSV. Duplicate ids are rejected."""
    items: list[Item] = []
    seen: dict[str, int] = {}
    f, reader = _open_csv(path, REQUIRED_COLUMNS, "CSV file")
    with f:
        for line_num, row in enumerate(reader, start=2):
            for col in REQUIRED_COLUMNS:
                if row.get(col) is None:
                    raise ValueError(f"Row {line_num}: missing value for column '{col}'")
            item_id = row["id"]
            if not item_id.strip():
                raise ValueError(f"Row {line_num}: empty id")
            if item_id in seen:
                raise ValueError(
                    f"Row {line_num}: duplicate id {item_id!r} (first seen on row {seen[item_id]}); "
                    "ids must be unique"
                )
            seen[item_id] = line_num
            label = row["human_label"].strip()
            if label not in VALID_LABELS:
                raise ValueError(
                    f"Row {line_num}: invalid human_label {row['human_label']!r}; "
                    f"expected one of {sorted(VALID_LABELS)}"
                )
            items.append(
                Item(
                    id=item_id,
                    domain=row["domain"],
                    difficulty=row["difficulty"],
                    prompt=row["prompt"],
                    response=row["response"],
                    human_label=label,
                    reference=row.get("reference") or "",
                )
            )
    if not items:
        raise ValueError(f"CSV file contains no data rows: {path}")
    return items


def load_pairs(path: str | os.PathLike[str]) -> list[tuple[str, str, str, str, None]]:
    """Load a pairwise CSV (id,prompt,response_a,response_b). Duplicate ids are rejected."""
    pairs: list[tuple[str, str, str, str, None]] = []
    seen: dict[str, int] = {}
    f, reader = _open_csv(path, PAIR_REQUIRED_COLUMNS, "Pairs CSV")
    with f:
        for line_num, row in enumerate(reader, start=2):
            for col in PAIR_REQUIRED_COLUMNS:
                if row.get(col) is None:
                    raise ValueError(f"Row {line_num}: missing value for column '{col}'")
            if row["id"] in seen:
                raise ValueError(
                    f"Row {line_num}: duplicate id {row['id']!r} (first seen on row {seen[row['id']]})"
                )
            seen[row["id"]] = line_num
            pairs.append((row["id"], row["prompt"], row["response_a"], row["response_b"], None))
    if not pairs:
        raise ValueError(f"Pairs CSV contains no data rows: {path}")
    return pairs
