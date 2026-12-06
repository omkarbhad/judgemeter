"""Real-judge path: retries, output validation, checkpoint/resume, localhost without a key."""
from __future__ import annotations

import json
import pathlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterator

import pytest

import judgemeter as jm


def completion(content: str) -> bytes:
    return json.dumps(
        {
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }
    ).encode("utf-8")


class FakeTransport:
    """Plays back scripted responses; an Exception entry is raised instead."""

    def __init__(self, script: list[Any], default: Any = None) -> None:
        self.script = list(script)
        self.default = default
        self.calls: list[dict[str, Any]] = []

    def __call__(self, url: str, body: bytes, headers: dict[str, str], timeout: float):
        self.calls.append({"url": url, "body": json.loads(body), "headers": dict(headers)})
        step = self.script.pop(0) if self.script else self.default
        if step is None:
            raise AssertionError("unexpected extra call")
        if isinstance(step, BaseException):
            raise step
        return step


def ok(content: str) -> tuple[int, dict[str, str], bytes]:
    return 200, {}, completion(content)


def client(transport: Any, sleeps: list[float] | None = None, **kw: Any) -> jm.ChatClient:
    rec = sleeps if sleeps is not None else []
    return jm.ChatClient("m", "http://127.0.0.1:1/v1", None, transport=transport, sleep=rec.append, **kw)


def items(n: int, label: str = "bad") -> list[jm.Item]:
    return [jm.Item(f"i{k}", "d", "core", "p", "r", label) for k in range(n)]


# ---------- retry / backoff ----------
def test_429_then_success_honours_retry_after() -> None:
    sleeps: list[float] = []
    t = FakeTransport([(429, {"Retry-After": "2"}, b"slow down"), ok('{"label": "good"}')])
    res = client(t, sleeps).complete("s", "u")
    assert res.text == '{"label": "good"}'
    assert sleeps == [2.0]
    assert len(t.calls) == 2


def test_5xx_and_network_errors_back_off_exponentially_then_give_up() -> None:
    sleeps: list[float] = []
    t = FakeTransport([(503, {}, b""), TimeoutError("t"), ConnectionResetError("r"), (500, {}, b"")])
    with pytest.raises(jm.JudgeError, match="after 4 attempts"):
        client(t, sleeps, max_attempts=4, base_delay=1.0).complete("s", "u")
    assert len(t.calls) == 4
    assert len(sleeps) == 3
    # equal jitter: attempt k waits in [cap/2, cap] with cap = base * 2**(k-1)
    for k, s in enumerate(sleeps, 1):
        cap = 2 ** (k - 1)
        assert cap / 2 <= s <= cap


def test_non_retryable_status_fails_fast() -> None:
    t = FakeTransport([(401, {}, b"bad key")])
    with pytest.raises(jm.JudgeError, match="HTTP 401"):
        client(t).complete("s", "u")
    assert len(t.calls) == 1


def test_parse_retry_after_http_date() -> None:
    from datetime import datetime, timezone

    now = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    assert jm.parse_retry_after("Thu, 01 Jan 2026 00:00:05 GMT", now=now) == 5.0
    assert jm.parse_retry_after("soon") is None
    assert jm.parse_retry_after(None) is None


# ---------- output validation ----------
@pytest.mark.parametrize(
    "text,expected",
    [
        ('{"label": "Good", "rationale": "fine"}', ("good", "ok")),
        ('Sure! {"label": " BAD "}', ("bad", "ok")),
        ('{"label": "maybe"}', (None, "invalid_label")),
        ("I think it is good", (None, "unparseable")),
        ('{"label": 1}', (None, "unparseable")),
        ('{"verdict": "good"}', (None, "unparseable")),
        ("", (None, "unparseable")),
    ],
)
def test_parse_judge_output(text: str, expected: tuple[str | None, str]) -> None:
    label, status, _ = jm.parse_judge_output(text, ("good", "bad"))
    assert (label, status) == expected


def test_garbage_and_invalid_labels_are_excluded_not_counted_as_bad(tmp_path: pathlib.Path) -> None:
    its = items(10, "bad")
    # 5 valid false passes ("Good"), 3 garbage, 2 invalid labels
    t = FakeTransport(
        [ok('{"label": "Good"}')] * 5 + [ok("no json here")] * 3 + [ok('{"label": "neutral"}')] * 2
    )
    verdicts = jm.judge_openai_items(its, client(t))
    assert [v.status for v in verdicts].count("ok") == 5
    rep = jm.build_report(its, verdicts, "openai", "m", 0.0, 0.0, tmp_path)
    # Before the fix garbage became "bad" and TNR read 0.5; now only real verdicts count.
    assert rep["n_scored"] == 5
    assert rep["tnr_on_bad"] == 0.0
    f = rep["judge_output_failures"]
    assert (f["n_unparseable"], f["n_invalid_label"], f["failure_rate"], f["level"]) == (3, 2, 0.5, "DEFECT")
    assert any(x["code"] == "JUDGE-OUTPUT-FAILURES" and x["level"] == "DEFECT" for x in rep["findings"])
    assert "unparseable" in (tmp_path / "report.md").read_text(encoding="utf-8")


def test_low_failure_rate_is_warn_not_defect() -> None:
    f = jm.judge_output_failures(["ok"] * 99 + ["unparseable"], max_failure_rate=0.05)
    assert f["level"] == "WARN"


# ---------- checkpoint / resume ----------
class Crash(Exception):
    """Simulates the process dying mid-run (not a retryable network error)."""


def test_resume_after_crash_skips_completed_calls(tmp_path: pathlib.Path) -> None:
    ck = tmp_path / "ck.jsonl"
    fp = {"mode": "binary", "model": "m", "base_url": "x"}
    its = items(5)
    t1 = FakeTransport([ok('{"label": "bad"}'), ok('{"label": "good"}'), Crash()])
    with pytest.raises(Crash):
        jm.judge_openai_items(its, client(t1), jm.Checkpoint(ck, fp))
    assert len(ck.read_text(encoding="utf-8").splitlines()) == 2

    t2 = FakeTransport([], default=ok('{"label": "bad"}'))
    verdicts = jm.judge_openai_items(its, client(t2), jm.Checkpoint(ck, fp))
    assert len(t2.calls) == 3  # only the three items not yet judged
    assert [v.label for v in verdicts] == ["bad", "good", "bad", "bad", "bad"]
    assert len(ck.read_text(encoding="utf-8").splitlines()) == 5


def test_checkpoint_tolerates_torn_line_and_rejects_other_setup(tmp_path: pathlib.Path) -> None:
    ck = tmp_path / "ck.jsonl"
    fp = {"mode": "binary", "model": "m", "base_url": "x"}
    c = jm.Checkpoint(ck, fp)
    c.put("a", {"label": "good", "status": "ok"})
    with open(ck, "a", encoding="utf-8") as f:
        f.write('{"key": "b", "finger')  # crash mid-write
    c2 = jm.Checkpoint(ck, fp)
    assert c2.get("a") is not None and c2.get("b") is None
    c2.put("b", {"label": "bad", "status": "ok"})
    assert jm.Checkpoint(ck, fp).get("b")["label"] == "bad"
    with pytest.raises(ValueError, match="different judge setup"):
        jm.Checkpoint(ck, {**fp, "model": "other"})


# ---------- local OpenAI-compatible server (llama-server style) ----------
@pytest.fixture
def local_server() -> Iterator[dict[str, Any]]:
    state: dict[str, Any] = {"script": [], "auth": [], "bodies": []}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", 0))
            state["bodies"].append(json.loads(self.rfile.read(length)))
            state["auth"].append(self.headers.get("Authorization"))
            status, headers, body = state["script"].pop(0) if state["script"] else ok('{"label": "Good"}')
            self.send_response(status)
            for k, v in headers.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: Any) -> None:
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    state["base_url"] = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    yield state
    srv.shutdown()
    srv.server_close()


def test_real_http_429_then_success(local_server: dict[str, Any]) -> None:
    local_server["script"] = [(429, {"Retry-After": "0"}, b"busy"), ok('{"label": "bad"}')]
    sleeps: list[float] = []
    c = jm.ChatClient("m", local_server["base_url"], None, sleep=sleeps.append)
    assert jm.parse_judge_output(c.complete("s", "u").text, ("good", "bad"))[0] == "bad"
    assert sleeps == [0.0]
    assert len(local_server["bodies"]) == 2


def test_cli_localhost_without_api_key(
    local_server: dict[str, Any], tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(jm, "DEFAULT_API_KEY_PATH", tmp_path / "absent")
    monkeypatch.delenv("JUDGEMETER_API_KEY", raising=False)
    data = tmp_path / "d.csv"
    data.write_text(
        "id,domain,difficulty,prompt,response,human_label\n1,a,core,p,r,good\n2,a,core,p,r,bad\n",
        encoding="utf-8",
    )
    out = tmp_path / "out"
    rc = jm.main(
        ["--data", str(data), "--judge", "openai", "--model", "local", "--base-url",
         local_server["base_url"], "--out", str(out)]
    )
    assert rc == 0
    assert local_server["auth"] == [None, None]  # no key sent, none needed
    res = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert res["n_scored"] == 2 and res["confusion"]["bad->good"] == 1
    assert (out / "checkpoint_binary.jsonl").is_file()


def test_remote_base_url_requires_key(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(jm, "DEFAULT_API_KEY_PATH", tmp_path / "absent")
    monkeypatch.delenv("JUDGEMETER_API_KEY", raising=False)
    data = tmp_path / "d.csv"
    data.write_text("id,domain,difficulty,prompt,response,human_label\n1,a,core,p,r,good\n", encoding="utf-8")
    rc = jm.main(["--data", str(data), "--judge", "openai", "--model", "m",
                  "--base-url", "https://example.invalid/v1", "--out", str(tmp_path / "o")])
    assert rc == jm.EXIT_ERROR
    assert "API key not found" in capsys.readouterr().err


def test_remote_plain_http_is_rejected(tmp_path: pathlib.Path) -> None:
    with pytest.raises(SystemExit) as exc:
        jm.main(["--data", "x.csv", "--judge", "openai", "--model", "m",
                 "--base-url", "http://example.invalid/v1", "--out", str(tmp_path)])
    assert exc.value.code == jm.EXIT_USAGE


def test_is_local_base_url() -> None:
    assert jm.is_local_base_url("http://127.0.0.1:8080/v1")
    assert jm.is_local_base_url("http://localhost:8080/v1")
    assert jm.is_local_base_url("http://[::1]:8080/v1")
    assert not jm.is_local_base_url("https://api.openai.com/v1")
    assert not jm.is_local_base_url("http://localhost.evil.com/v1")
