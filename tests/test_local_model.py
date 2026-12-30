"""The model on this machine's own GPU: choosing a build, starting the server, talking to it. A stand-in plays the part of vLLM."""
import socket
import stat
import sys

import pytest

from testbed import local_model as lm

STAND_IN = '''#!{python}
import json, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
a = sys.argv
if "broken" in a[2]:
    print("(EngineCore pid=1) ERROR [core.py:1] FileNotFoundError: No such file or directory: 'ninja'")
    print("(APIServer pid=2) noise\\n" * 60)
    sys.exit("(APIServer pid=2) RuntimeError: Engine core initialization failed. See root cause above.")
model = a[a.index("--served-model-name") + 1]
class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *x): ...
    def out(self, d):
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(d))); self.end_headers(); self.wfile.write(d)
    def do_GET(self): self.out(b"{{}}")
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert b["model"] == model
        if "tools" not in b:
            say = "!!!!!!" if "nonsense" in model else "Paris."
            return self.out(json.dumps({{"choices": [{{"message": {{"content": say}}}}]}}).encode())
        assert b["tool_choice"] == "required"
        if "--enable-auto-tool-choice" not in a or "--tool-call-parser" not in a:       # as vLLM does
            self.send_response(400); self.send_header("Content-Length", "9"); self.end_headers(); return self.wfile.write(b"no parser")
        t = b["tools"][0]["function"]
        args = {{"radars": [{{"query": "q"}}]}} if "radars" in t["parameters"]["properties"] else {{"name": "Paris"}} if t["name"] == "city" else {{"relevant": False, "confidence": 0.9, "asks_assessor": False}}
        self.out(json.dumps({{"id": "x", "object": "chat.completion", "created": 1, "model": model, "usage": {{"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}},
            "choices": [{{"index": 0, "finish_reason": "tool_calls", "message": {{"role": "assistant", "content": None,
            "tool_calls": [{{"id": "c", "type": "function", "function": {{"name": t["name"], "arguments": json.dumps(args)}}}}]}}}}]}}).encode())
ThreadingHTTPServer(("127.0.0.1", int(a[a.index("--port") + 1])), H).serve_forever()
'''


@pytest.fixture
def vllm(tmp_path, monkeypatch):
    p = tmp_path / "vllm"
    p.write_text(STAND_IN.format(python=sys.executable))
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        monkeypatch.setattr(lm, "PORT", s.getsockname()[1])
    for v in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(v, "127.0.0.1")
    return str(p)


def test_the_build_fits_the_gpu():
    assert [(lm.pick(gb).model.rsplit("-", 1)[1], lm.pick(gb).parallel) for gb in (22, 24, 40, 80, 96)] == [("Int4", 4), ("Int4", 4), ("FP8", 8), ("FP8", 24), ("FP8", 24)]
    t4 = lm.pick(15)
    assert "3.5-9B" in t4.model and t4.fallback.model == "Qwen/Qwen3-8B-AWQ" and lm.pick(15, "my/model").fallback is None
    for gb, say in ((8, "only 8 GB"), (0, "TPU")):
        with pytest.raises(SystemExit, match=say):
            lm.pick(gb)
    assert lm.pick(40, "some/other-model") == lm.Build("some/other-model", 38, 24576, 8)
    for b in (t4, t4.fallback, lm.pick(15, "my/model")):
        cmd = lm.command(b)
        assert cmd[cmd.index("--attention-backend") + 1] == "TRITON_ATTN"
    assert "--attention-backend" not in lm.command(lm.pick(40))


def test_the_cache_cannot_mix_up_models_or_thinking():
    b, c = lm.pick(40), lm.pick(24)
    assert len({lm.environment(x, thinking=t)["MISTABRA_MODEL"] for x in (b, c) for t in (False, True)}) == 4
    for t in (False, True):
        env, cmd = lm.environment(c, thinking=t), lm.command(c, thinking=t)
        assert cmd[cmd.index("--served-model-name") + 1] == env["MISTABRA_MODEL"]
        assert int(env["MISTABRA_MAX_TOKENS"]) <= c.context // 2, "room for the question"


def test_it_starts_answers_and_is_measured(vllm, tmp_path, monkeypatch):
    b = lm.pick(40)
    p, used = lm.serve(b, vllm=vllm, log=tmp_path / "v.log", wait=20, say=lambda *_: None)
    try:
        assert used == b
        monkeypatch.delenv("MISTABRA_FORCE_FAKE", raising=False)
        for k, v in lm.environment(b).items():
            monkeypatch.setenv(k, v)
        r = lm.check(6, say=lambda *_: None)
        assert r["calls"] >= 6 and r["failed"] == 0
        with pytest.raises(SystemExit, match="already answers"):
            lm.serve(b, vllm=vllm, log=tmp_path / "w.log")
    finally:
        lm.stop(p)
    assert not lm.answers()


def test_a_server_that_stops_says_why(vllm, tmp_path):
    with pytest.raises(SystemExit, match="ninja"):
        lm.serve(lm.Build("broken/model", 1, 1000, 1), vllm=vllm, log=tmp_path / "v.log", wait=20, say=lambda *_: None)


@pytest.mark.parametrize("first, why", [("broken/model", "did not start"), ("nonsense/model", "does not answer sensibly")])
def test_a_model_that_fails_makes_way_for_the_next(vllm, tmp_path, first, why):
    said, good = [], lm.Build("good/model", 1, 1000, 1)
    p, used = lm.serve(lm.Build(first, 1, 1000, 1, fallback=good), vllm=vllm, log=tmp_path / "v.log", wait=20, say=said.append)
    try:
        assert used == good and lm.answers() and any(why in x for x in said) and (tmp_path / "v-first.log").exists()
    finally:
        lm.stop(p)


def test_a_server_that_refuses_structured_answers_is_noticed_at_the_start(vllm, tmp_path, monkeypatch):
    cmd = lm.command
    monkeypatch.setattr(lm, "command", lambda *a, **k: [x for x in cmd(*a, **k) if x not in ("--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder")])
    with pytest.raises(SystemExit, match="no parser"):
        lm.serve(lm.pick(15), vllm=vllm, log=tmp_path / "v.log", wait=20, say=lambda *_: None)
    assert not lm.answers()


def test_an_interrupted_start_leaves_nothing_running(tmp_path, monkeypatch):
    slow = tmp_path / "vllm"
    slow.write_text("#!/bin/sh\ntrap '' TERM\necho loading weights\nsleep 300 &\nwait\nsleep 300\n")       # does not leave when asked, and has a child
    slow.chmod(0o755)
    started, real, nap = [], lm.subprocess.Popen, lm.time.sleep
    monkeypatch.setattr(lm.subprocess, "Popen", lambda *a, **k: started.append(real(*a, **k)) or started[-1])

    def interrupted():
        nap(0.5)
        raise KeyboardInterrupt
    monkeypatch.setattr(lm, "answers", lambda: started and interrupted())
    monkeypatch.setattr(lm.time, "sleep", lambda s: nap(0.02))
    with pytest.raises(KeyboardInterrupt):
        lm.serve(lm.Build("m", 1, 1000, 1), vllm=str(slow), log=tmp_path / "v.log", say=lambda *_: None)
    assert lm.last_line(tmp_path / "v.log") == "loading weights" and not lm.running(started[0].pid)


def test_the_check_stops_when_it_knows_the_speed(vllm, tmp_path, monkeypatch):
    b, said = lm.pick(40), []
    p, _ = lm.serve(b, vllm=vllm, log=tmp_path / "v.log", wait=20, say=lambda *_: None)
    try:
        monkeypatch.delenv("MISTABRA_FORCE_FAKE", raising=False)
        for k, v in lm.environment(b).items():
            monkeypatch.setenv(k, v)
        assert lm.check(6, say=said.append, limit=-1)["calls"] == 0 and "up to 6" in said[0]
    finally:
        lm.stop(p)


def test_the_notebook_is_valid_and_its_code_compiles():
    import ast
    import json
    from pathlib import Path
    nb = json.loads((Path(__file__).parent.parent / "notebooks" / "mistabra_colab.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and len({c["id"] for c in nb["cells"]}) == len(nb["cells"])
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            ast.parse("".join(ln[:len(ln) - len(ln.lstrip())] + "pass\n" if ln.lstrip().startswith(("!", "%")) else ln for ln in c["source"]))
