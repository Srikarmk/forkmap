import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from forkmap.proxy import Recorder, make_handler
from forkmap.trace import load


class FakeModel(BaseHTTPRequestHandler):
    """Calls `lookup` until a tool result is in the conversation, then answers. OpenAI and Anthropic shapes."""
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        msgs = body["messages"]
        if self.path == "/v1/messages":
            has_result = any(isinstance(m["content"], list) and any(b.get("type") == "tool_result" for b in m["content"])
                             for m in msgs)
            out = {"content": [{"type": "text", "text": "done"}]} if has_result else \
                {"content": [{"type": "tool_use", "id": "t1", "name": "lookup", "input": {"q": msgs[0]["content"]}}]}
        else:
            has_result = any(m["role"] == "tool" for m in msgs)
            msg = {"role": "assistant", "content": "done"} if has_result else {
                "role": "assistant", "content": None,
                "tool_calls": [{"id": "c1", "type": "function",
                                "function": {"name": "lookup", "arguments": json.dumps({"q": msgs[0]["content"]})}}]}
            out = {"choices": [{"message": msg}]}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def servers(tmp_path):
    up = ThreadingHTTPServer(("127.0.0.1", 0), FakeModel)
    rec = Recorder(tmp_path / "runs.jsonl", "v1", idle=0)
    px = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(f"http://127.0.0.1:{up.server_port}", rec))
    for s in (up, px):
        threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{px.server_port}", rec, tmp_path / "runs.jsonl"
    up.shutdown()
    px.shutdown()


def post(url, body, headers=None):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", **(headers or {})})
    return json.loads(urllib.request.urlopen(req).read())


def openai_run(base, q):
    msgs = [{"role": "user", "content": q}]
    r = post(base + "/v1/chat/completions", {"model": "m", "messages": msgs})
    msgs.append(r["choices"][0]["message"])
    msgs.append({"role": "tool", "tool_call_id": "c1", "content": "42"})
    r = post(base + "/v1/chat/completions", {"model": "m", "messages": msgs})
    return r["choices"][0]["message"]["content"]


def test_openai_shape_recorded(servers):
    base, rec, out = servers
    assert openai_run(base, "hello") == "done"
    rec.flush()
    (run,) = load(out)
    assert [s.tool for s in run.steps] == ["lookup"] and run.steps[0].args == {"q": "hello"} and run.end == "answer"


def test_anthropic_shape_recorded(servers):
    base, rec, out = servers
    msgs = [{"role": "user", "content": "hi"}]
    r = post(base + "/v1/messages", {"model": "m", "max_tokens": 10, "messages": msgs})
    msgs += [{"role": "assistant", "content": r["content"]},
             {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "42"}]}]
    post(base + "/v1/messages", {"model": "m", "max_tokens": 10, "messages": msgs})
    rec.flush()
    (run,) = load(out)
    assert [s.tool for s in run.steps] == ["lookup"] and run.end == "answer"


def test_identical_concurrent_runs_stay_separate(servers):
    base, rec, out = servers
    ts = [threading.Thread(target=openai_run, args=(base, "same question")) for _ in range(6)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    rec.flush()
    runs = load(out)
    assert len(runs) == 6 and all(len(r.steps) == 1 and r.end == "answer" for r in runs)
    assert len({r.task for r in runs}) == 1


def test_explicit_headers(servers):
    base, rec, out = servers
    post(base + "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "x"}]},
         {"X-Forkmap-Task": "my-task", "X-Forkmap-Run": "r7"})
    rec.flush(force=True)
    (run,) = load(out)
    assert run.task == "my-task" and run.run == "r7" and run.end == "limit"


def test_langchain_adapter():
    from types import SimpleNamespace as M

    from forkmap.integrations.langchain import from_messages
    msgs = [M(type="human"), M(type="ai", tool_calls=[{"name": "a", "args": {"x": 1}}], content="", response_metadata={}),
            M(type="tool"), M(type="ai", tool_calls=[], content="ok", response_metadata={}), M(type="human"),
            M(type="ai", tool_calls=[], content="better", response_metadata={})]
    r = from_messages(msgs, "t", "v", passed=True)
    assert [s.tool for s in r.steps] == ["a", "(user turn)"] and r.end == "answer"


def test_sample_resumes(tmp_path):
    from forkmap import Run, Step, sample
    calls = []

    def agent(task, seed):
        calls.append((task, seed))
        return Run(task, "", [Step("x")], passed=seed % 2 == 0)
    out = tmp_path / "s.jsonl"
    sample(agent, ["a", "b"], 3, out, "v")
    sample(agent, ["a", "b"], 4, out, "v")
    assert len(calls) == 8 and len(load(out)) == 8
