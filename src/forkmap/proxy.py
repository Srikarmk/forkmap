"""A recording proxy: point an agent's model base URL at it and every tool call the model makes is written as
a forkmap run, whatever language or framework the agent is written in.

    forkmap proxy --upstream https://api.anthropic.com --out runs.jsonl --variant prompt-v2
    # then, in the agent: base_url = "http://127.0.0.1:8765"

It understands three request shapes, non-streaming:
  - Anthropic Messages      POST /v1/messages              (tool_use blocks)
  - OpenAI-compatible chat  POST /v1/chat/completions      (message.tool_calls; also Ollama's /v1 and vLLM)
  - Ollama native chat      POST /api/chat                 (message.tool_calls)
Anything else, including streaming requests, is passed through untouched and not recorded.

How calls become runs. An agent's requests repeat the whole conversation each time, so a request is matched to
the run whose recorded tool calls equal the tool calls already in the request's history, among runs with the
same first user message. Two runs with identical histories are interchangeable, so a tie can go either way
without changing any count. A run ends when the model replies without a tool call and nothing continues the
conversation for `idle` seconds (a later user turn, such as a retry, continues it). For exact control, send
headers: X-Forkmap-Task names the task, X-Forkmap-Run names the run.

Outcomes are not known to the proxy: runs are written with passed = null; grade them afterwards.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .canon import token
from .trace import Run, Step

USER_TURN = "(user turn)"
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
       "transfer-encoding", "upgrade", "host", "content-length", "accept-encoding"}


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
    return ""


def _args(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    try:
        v = json.loads(raw or "{}")
        return v if isinstance(v, dict) else {"_": v}
    except (TypeError, ValueError):
        return {"_raw": raw}


def history(path: str, req: dict) -> tuple[str, list[Step]]:
    """(first user message, the steps already taken) from a request body."""
    msgs = req.get("messages") or []
    first = next((_text(m.get("content")) for m in msgs if m.get("role") == "user"), "")
    steps: list[Step] = []
    seen_answer = False
    for m in msgs:
        role = m.get("role")
        if role == "assistant":
            calls = response_steps(path, {"message": m, "content": m.get("content"), "choices": [{"message": m}]})
            steps += calls
            seen_answer = not calls
        elif role == "user" and seen_answer:
            # a user turn after a final answer (a retry, a correction) continues the run as a step
            if not (isinstance(m.get("content"), list) and any(
                    isinstance(b, dict) and b.get("type") == "tool_result" for b in m["content"])):
                steps.append(Step(USER_TURN))
            seen_answer = False
    return first, steps


def response_steps(path: str, body: dict) -> list[Step]:
    """Tool calls in a model reply (or in an assistant message being replayed in a request)."""
    if path.endswith("/v1/messages"):
        content = body.get("content")
        if not isinstance(content, list):
            return []
        return [Step(b["name"], _args(b.get("input"))) for b in content
                if isinstance(b, dict) and b.get("type") == "tool_use"]
    if path.endswith("/chat/completions"):
        ch = (body.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
    else:  # ollama /api/chat
        msg = body.get("message") or {}
    out = []
    for c in msg.get("tool_calls") or []:
        fn = c.get("function") or {}
        if fn.get("name"):
            out.append(Step(fn["name"], _args(fn.get("arguments"))))
    return out


@dataclass
class Thread:
    task: str
    run: str
    first: str
    steps: list[Step] = field(default_factory=list)
    answered_at: float | None = None
    explicit: bool = False
    pending: bool = False  # a request is in flight; its twin requests must not share it


class Recorder:
    """Threads requests into runs and writes finished runs. Thread-safe."""

    def __init__(self, out: str | Path, variant: str, idle: float = 20.0):
        self.out, self.variant, self.idle = Path(out), variant, idle
        self.lock = threading.Lock()
        self.open: list[Thread] = []
        self.count = 0

    def _key(self, steps):
        return [token(s, "args") for s in steps]

    def thread_for(self, path: str, req: dict, headers) -> Thread:
        first, steps = history(path, req)
        task = headers.get("X-Forkmap-Task") or "task-" + hashlib.sha256(first.encode()).hexdigest()[:8]
        run = headers.get("X-Forkmap-Run")
        with self.lock:
            if run:
                for t in self.open:
                    if t.run == run:
                        t.answered_at, t.pending = None, True
                        return t
                t = Thread(task, run, first, list(steps), explicit=True, pending=True)
                self.open.append(t)
                return t
            want = self._key(steps)
            for t in self.open:
                if not t.explicit and not t.pending and t.answered_at is None and t.first == first \
                        and self._key(t.steps) == want:
                    t.pending = True
                    return t
            # the user turn that continues an answered run arrives as one more step in the history
            for t in self.open:
                if not t.explicit and not t.pending and t.first == first and t.answered_at is not None and \
                        self._key(t.steps) == want[: len(t.steps)] and want[len(t.steps):] == [USER_TURN]:
                    t.steps.append(Step(USER_TURN))
                    t.answered_at, t.pending = None, True
                    return t
            self.count += 1
            t = Thread(task, f"proxy-{int(time.time())}-{self.count}", first, list(steps), pending=True)
            self.open.append(t)
            return t

    def reply(self, t: Thread, path: str, body: dict) -> None:
        calls = response_steps(path, body)
        with self.lock:
            t.pending = False
            t.steps += calls
            if not calls:
                t.answered_at = time.time()

    def release(self, t: Thread) -> None:
        with self.lock:
            t.pending = False

    def flush(self, force: bool = False) -> int:
        now, done = time.time(), []
        with self.lock:
            for t in list(self.open):
                if t.answered_at is not None and (force or now - t.answered_at >= self.idle):
                    done.append(Run(t.task, self.variant, t.steps, "answer", None, t.run))
                    self.open.remove(t)
                elif force:
                    done.append(Run(t.task, self.variant, t.steps, "limit", None, t.run, {"unfinished": True}))
                    self.open.remove(t)
        if done:
            with self.out.open("a") as f:
                for r in done:
                    f.write(json.dumps(r.to_json()) + "\n")
        return len(done)


def make_handler(upstream: str, rec: Recorder):
    upstream = upstream.rstrip("/")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):  # quiet
            pass

        def _forward(self, method: str):
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n) if n else None
            try:
                body = json.loads(raw) if raw else None
            except ValueError:
                body = None
            path = self.path.split("?")[0]
            record = (method == "POST" and isinstance(body, dict) and not body.get("stream", path == "/api/chat")
                      and (path.endswith("/v1/messages") or path.endswith("/chat/completions") or path == "/api/chat"))
            thread = rec.thread_for(path, body, self.headers) if record else None
            headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP and not k.startswith("X-Forkmap")}
            req = urllib.request.Request(upstream + self.path, data=raw, headers=headers, method=method)
            try:
                resp = urllib.request.urlopen(req, timeout=600)
                status, rh, data = resp.status, resp.headers, resp.read()
            except urllib.error.HTTPError as e:
                status, rh, data = e.code, e.headers, e.read()
            except OSError as e:
                status, rh, data = 502, {}, json.dumps({"error": f"forkmap proxy: upstream unreachable: {e}"}).encode()
            if thread is not None:
                try:
                    if status != 200:
                        raise ValueError
                    rec.reply(thread, path, json.loads(data))
                except ValueError:
                    rec.release(thread)
            self.send_response(status)
            for k, v in rh.items():
                if k.lower() not in HOP:
                    self.send_header(k, v)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            self._forward("POST")

        def do_GET(self):
            self._forward("GET")

    return Handler


def serve(upstream: str, out: str | Path, variant: str, host: str = "127.0.0.1", port: int = 8765,
          idle: float = 20.0) -> None:
    rec = Recorder(out, variant, idle)
    srv = ThreadingHTTPServer((host, port), make_handler(upstream, rec))
    stop = threading.Event()

    def flusher():
        while not stop.wait(1.0):
            rec.flush()
    threading.Thread(target=flusher, daemon=True).start()
    print(f"forkmap proxy on http://{host}:{port} -> {upstream}, writing {out} (variant {variant}); Ctrl-C ends",
          flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        srv.server_close()
        n = rec.flush(force=True)
        print(f"\nwrote {n} remaining run(s)")
