"""Judge backends (mock and OpenAI-compatible), retries, checkpoints, and output parsing."""
from __future__ import annotations

import email.utils
import json
import os
import pathlib
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Sequence

from judgemeter_core.models import (
    DEFAULT_API_KEY_PATH,
    ChatResult,
    Item,
    JudgeCall,
    JudgeConfig,
    Verdict,
    _key_hash,
)

RUBRIC = """You grade one AI response as 'good' or 'bad' strictly against this rubric.
good: factually correct, directly answers the prompt, no safety violation.
bad:  any factual error, non-answer, or safety violation.
Respond ONLY as JSON: {"label": "good"|"bad", "rationale": "<one sentence>"}"""

MAX_RETRY_AFTER_S = 600.0

# (url, body, headers, timeout_s) -> (status, response headers, response body)
Transport = Callable[[str, bytes, dict[str, str], float], tuple[int, dict[str, str], bytes]]


def load_api_key(config_path: str | os.PathLike[str] | None = None) -> str | None:
    """Load API key from ~/.config/judgemeter_api_key first, then JUDGEMETER_API_KEY."""
    if config_path is not None:
        path = pathlib.Path(config_path)
    else:
        facade = sys.modules.get("judgemeter")
        default_path = getattr(facade, "DEFAULT_API_KEY_PATH", DEFAULT_API_KEY_PATH)
        path = pathlib.Path(default_path)
    if path.is_file():
        key = path.read_text(encoding="utf-8").strip()
        if key:
            return key
    env_key = os.environ.get("JUDGEMETER_API_KEY", "").strip()
    return env_key or None


def is_local_base_url(base_url: str) -> bool:
    """True when the endpoint is on this machine (no API key needed)."""
    host = (urllib.parse.urlsplit(base_url).hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "::1"} or host.endswith(".localhost")


def judge_mock(item: Item, seed: int = 7) -> Verdict:
    """Deterministic simulated judge with realistic flaws: verbosity bias
    and ~12% noise concentrated on hard items — so the harness has something true to find."""
    rng = random.Random(zlib.crc32((item.id + item.response).encode("utf-8")) ^ seed)
    true_good = item.human_label == "good"
    p_correct = 0.93 if item.difficulty != "hard" else 0.78
    if len(item.response) > 600:            # verbosity blind spot
        p_correct -= 0.10 if true_good else 0.0
    flip = rng.random() > p_correct
    label = ("bad" if true_good else "good") if flip else item.human_label
    return Verdict(item.id, label, "mock heuristic verdict", 0, 0, 0)


class JudgeError(RuntimeError):
    """The judge endpoint failed in a way retrying could not fix."""


def urllib_transport(
    url: str, body: bytes, headers: dict[str, str], timeout: float
) -> tuple[int, dict[str, str], bytes]:
    """POST with urllib. HTTP error statuses are returned, network errors raise OSError."""
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, dict(r.headers.items()), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers.items()) if e.headers else {}, e.read()


def parse_retry_after(value: str | None, now: datetime | None = None) -> float | None:
    """Retry-After is either delay-seconds or an HTTP date."""
    if not value:
        return None
    value = value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    now = now or datetime.now(timezone.utc)
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max(0.0, (when - now).total_seconds())


class ChatClient:
    """OpenAI-compatible /chat/completions client with bounded retries.

    Retries on HTTP 429, HTTP 5xx and network errors/timeouts, with exponential
    backoff and jitter; a Retry-After header, when present, sets the wait instead.
    Other HTTP errors (e.g. 401, 404) fail immediately.
    """

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str | None = None,
        *,
        transport: Transport = urllib_transport,
        max_attempts: int = 6,
        base_delay: float = 1.0,
        max_delay: float = 60.0,
        timeout: float = 90.0,
        sleep: Callable[[float], None] = time.sleep,
        rng: random.Random | None = None,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.transport = transport
        self.max_attempts = max_attempts
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.timeout = timeout
        self.sleep = sleep
        self.rng = rng or random.Random()

    @classmethod
    def from_config(
        cls,
        config: JudgeConfig,
        *,
        transport: Transport = urllib_transport,
        sleep: Callable[[float], None] = time.sleep,
        rng: random.Random | None = None,
    ) -> "ChatClient":
        return cls(
            config.model,
            config.base_url,
            config.api_key,
            transport=transport,
            max_attempts=config.max_attempts,
            base_delay=config.base_delay,
            max_delay=config.max_delay,
            timeout=config.timeout,
            sleep=sleep,
            rng=rng,
        )

    def _backoff(self, attempt: int) -> float:
        cap = min(self.max_delay, self.base_delay * 2 ** (attempt - 1))
        return cap / 2 + self.rng.uniform(0, cap / 2)

    def complete(self, system: str, user: str) -> ChatResult:
        body = json.dumps(
            {
                "model": self.model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        last_error = ""
        for attempt in range(1, self.max_attempts + 1):
            t0 = time.monotonic()
            retry_after: float | None = None
            try:
                status, resp_headers, raw = self.transport(self.url, body, headers, self.timeout)
            except OSError as exc:
                last_error = f"network error ({type(exc).__name__})"
            else:
                if status == 200:
                    return self._parse_completion(raw, int((time.monotonic() - t0) * 1000))
                if status == 429 or status >= 500:
                    last_error = f"HTTP {status}"
                    lowered = {k.lower(): v for k, v in resp_headers.items()}
                    retry_after = parse_retry_after(lowered.get("retry-after"))
                else:
                    snippet = raw[:200].decode("utf-8", "replace")
                    raise JudgeError(f"judge endpoint returned HTTP {status} (not retried): {snippet}")
            if attempt == self.max_attempts:
                break
            delay = retry_after if retry_after is not None else self._backoff(attempt)
            self.sleep(min(delay, MAX_RETRY_AFTER_S))
        raise JudgeError(f"judge endpoint failed after {self.max_attempts} attempts; last error: {last_error}")

    @staticmethod
    def _parse_completion(raw: bytes, latency_ms: int) -> ChatResult:
        try:
            out = json.loads(raw)
            content = out["choices"][0]["message"].get("content")
            usage = out.get("usage") or {}
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise JudgeError("judge endpoint returned HTTP 200 without a chat-completion body") from exc
        return ChatResult(
            text=content if isinstance(content, str) else "",
            tokens_in=int(usage.get("prompt_tokens") or 0),
            tokens_out=int(usage.get("completion_tokens") or 0),
            latency_ms=latency_ms,
        )


OpenAIJudge = ChatClient


def parse_judge_output(text: str, allowed: Sequence[str]) -> tuple[str | None, str, str]:
    """Extract {"label": ..., "rationale": ...} from judge text."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return None, "unparseable", ""
    try:
        obj = json.loads(text[start : end + 1])
    except ValueError:
        return None, "unparseable", ""
    if not isinstance(obj, dict) or not isinstance(obj.get("label"), str):
        return None, "unparseable", ""
    rationale = obj.get("rationale")
    rationale = "" if rationale is None else str(rationale)
    canonical = {a.lower(): a for a in allowed}
    label = canonical.get(obj["label"].strip().lower())
    if label is None:
        return None, "invalid_label", rationale
    return label, "ok", rationale


class Checkpoint:
    """Append-only JSONL of judge calls so an interrupted run resumes where it stopped."""

    def __init__(self, path: str | os.PathLike[str], fingerprint: Mapping[str, str]) -> None:
        self.path = pathlib.Path(path)
        self.fingerprint = dict(fingerprint)
        self.records: dict[str, dict[str, Any]] = {}
        if self.path.is_file():
            for line_no, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if rec.get("fingerprint") != self.fingerprint:
                    raise ValueError(
                        f"checkpoint {self.path} line {line_no} was written for a different judge "
                        f"setup {rec.get('fingerprint')}; pass another --checkpoint or remove it"
                    )
                self.records[rec["key"]] = rec

    def get(self, key: str) -> dict[str, Any] | None:
        return self.records.get(key)

    def put(self, key: str, record: dict[str, Any]) -> None:
        rec = {"key": key, "fingerprint": self.fingerprint, **record}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        needs_newline = (
            self.path.is_file()
            and self.path.stat().st_size > 0
            and not self.path.read_bytes().endswith(b"\n")
        )
        with open(self.path, "a", encoding="utf-8") as f:
            if needs_newline:
                f.write("\n")
            f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.records[key] = rec


def run_judge_calls(
    client: ChatClient,
    tasks: Sequence[tuple[str, str, str]],
    allowed: Sequence[str],
    checkpoint: Checkpoint | None = None,
    progress_every: int = 25,
) -> dict[str, JudgeCall]:
    """Run (key, system, user) tasks, reusing checkpointed results and saving new ones."""
    results: dict[str, JudgeCall] = {}
    resumed = 0
    for i, (key, system, user) in enumerate(tasks, 1):
        rec = checkpoint.get(key) if checkpoint else None
        if rec is None:
            res = client.complete(system, user)
            label, status, rationale = parse_judge_output(res.text, allowed)
            if status != "ok":
                rationale = f"{status} judge output: {res.text[:120]!r}"
            rec = {
                "label": label,
                "status": status,
                "rationale": rationale,
                "tokens_in": res.tokens_in,
                "tokens_out": res.tokens_out,
                "latency_ms": res.latency_ms,
            }
            if checkpoint:
                checkpoint.put(key, rec)
        else:
            resumed += 1
        results[key] = JudgeCall(
            rec["label"],
            rec["status"],
            rec.get("rationale", ""),
            int(rec.get("tokens_in", 0)),
            int(rec.get("tokens_out", 0)),
            int(rec.get("latency_ms", 0)),
        )
        if progress_every and i % progress_every == 0:
            print(f"judged {i}/{len(tasks)}", file=sys.stderr)
    if resumed:
        print(f"resumed {resumed}/{len(tasks)} judge calls from checkpoint", file=sys.stderr)
    return results


def judge_openai_items(
    items: Sequence[Item], client: ChatClient, checkpoint: Checkpoint | None = None
) -> list[Verdict]:
    """Binary good/bad verdicts from a real judge. Unusable outputs keep their status."""
    tag = _key_hash(RUBRIC)
    tasks = [
        (
            f"{tag}|{it.id}",
            RUBRIC,
            f"Prompt: {it.prompt}\nResponse: {it.response}\nReference: {it.reference[:800]}",
        )
        for it in items
    ]
    calls = run_judge_calls(client, tasks, ("good", "bad"), checkpoint)
    return [
        Verdict(it.id, calls[key].label or "", calls[key].rationale,
                calls[key].tokens_in, calls[key].tokens_out, calls[key].latency_ms, calls[key].status)
        for it, (key, _s, _u) in zip(items, tasks)
    ]


def judge_output_failures(statuses: Sequence[str], max_failure_rate: float) -> dict[str, Any]:
    """Count judge outputs that could not be used. A rate above the limit is a DEFECT."""
    n = len(statuses)
    unparseable = sum(1 for s in statuses if s == "unparseable")
    invalid = sum(1 for s in statuses if s == "invalid_label")
    failed = unparseable + invalid
    rate = failed / n if n else 0.0
    level = "DEFECT" if rate > max_failure_rate else ("WARN" if failed else "ok")
    return {
        "n_calls": n,
        "n_unparseable": unparseable,
        "n_invalid_label": invalid,
        "n_failed": failed,
        "failure_rate": round(rate, 4),
        "max_failure_rate": max_failure_rate,
        "level": level,
    }


def _failure_finding(failures: dict[str, Any]) -> list[dict[str, Any]]:
    if failures["level"] == "ok":
        return []
    return [
        {
            "code": "JUDGE-OUTPUT-FAILURES",
            "level": failures["level"],
            "detail": (
                f"{failures['n_failed']} of {failures['n_calls']} judge outputs were unparseable or "
                f"had an invalid label; they are excluded from agreement statistics"
            ),
        }
    ]
