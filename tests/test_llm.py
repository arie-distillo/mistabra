"""Access to models: answers in a schema, retries, errors, cache, records, logs, settings."""
import pytest

from mistabra.core import Settings
from mistabra.core.llm import OUTPUT_RETRIES, FakeProvider, Gateway, LLMAuthError, LLMOutputError, LLMTransportError, Recorder

V = {"risk_text": "r", "context": [], "hypotheses": []}


def _gw(provider, **kw):
    return Gateway(Settings(force_fake=True, **kw), provider)


def test_cache_and_record():
    p = FakeProvider()
    gw, rec = _gw(p), Recorder()
    gw.call("radar.derive", V, recorder=rec)
    gw.call("radar.derive", V, recorder=rec)
    assert gw.stats == {"calls": 1, "cached": 1, "errors": 0, "retries": 0} and p.calls == ["radar.derive"]
    assert [c.cached for c in rec.calls] == [False, True] and rec.calls[0].prompt_version == "3" and rec.calls[0].retries == 0


def test_disk_cache_survives_a_new_gateway(tmp_path):
    path = tmp_path / "c.sqlite"
    _gw(FakeProvider(), cache_path=path).call("radar.derive", V)
    p = FakeProvider()
    _gw(p, cache_path=path).call("radar.derive", V)
    assert p.calls == []


def test_validation_error_is_sent_back_and_fixed():
    answers = iter(['{"radars": "wrong"}', '{"radars": [{"query": "q"}]}'])
    p, rec = FakeProvider({"radar.derive": lambda d: next(answers)}), Recorder()
    gw = _gw(p)
    out = gw.call("radar.derive", V, recorder=rec)
    assert [r.query for r in out.radars] == ["q"] and p.calls == ["radar.derive"] * 2
    assert rec.calls[0].retries == 1 and gw.stats["retries"] == 1


@pytest.mark.parametrize("bad", ['{"radars": [42]}', "no json here", '{"radars": "wrong"}', '{"radars": ['])
def test_persistently_malformed_output_fails_after_retries(bad, tmp_path):
    import json
    log = tmp_path / "f.jsonl"
    p, rec = FakeProvider({"radar.derive": bad}), Recorder()
    with pytest.raises(LLMOutputError, match="radar.derive"):
        _gw(p, failure_log=log).call("radar.derive", V, recorder=rec)
    assert len(p.calls) == 1 + OUTPUT_RETRIES and rec.calls[0].ok is False
    entry = json.loads(log.read_text(encoding="utf-8").splitlines()[0])
    assert entry["task"] == "radar.derive" and "TASK: radar.derive" in entry["prompt"] and len(entry["messages"]) >= 2


def test_bare_string_radars_accepted():
    out = _gw(FakeProvider({"radar.derive": '{"radars": ["Does the episode report a blocked culvert?", {"query": "q2"}]}'})).call("radar.derive", V)
    assert [r.query for r in out.radars] == ["Does the episode report a blocked culvert?", "q2"]


def _raising(exc):
    n = {"calls": 0}

    def boom(d):
        n["calls"] += 1
        raise exc
    return FakeProvider({"radar.derive": boom}), n


def test_auth_error_not_retried():
    from pydantic_ai.exceptions import ModelHTTPError
    p, n = _raising(ModelHTTPError(401, "m", {"error": {"message": "User not found."}}))
    with pytest.raises(LLMAuthError, match="401"):
        _gw(p).call("radar.derive", V)
    assert n["calls"] == 1


def test_server_error_retried(monkeypatch):
    from pydantic_ai.exceptions import ModelHTTPError
    monkeypatch.setattr("mistabra.core.llm.gateway.time.sleep", lambda s: None)
    p, n = _raising(ModelHTTPError(503, "m", "busy"))
    with pytest.raises(LLMTransportError):
        _gw(p).call("radar.derive", V)
    assert n["calls"] == 4   # 429 and 5xx: up to 4 attempts


@pytest.mark.parametrize("provider,cls", [("openrouter", "OpenAIChatModel"), ("openai", "OpenAIChatModel"), ("anthropic", "AnthropicModel")])
def test_backend_builds_pydantic_ai_models(provider, cls):
    from mistabra.core.llm import Backend
    b = Backend(Settings(provider=provider, api_key="k", base_url="http://localhost:11434/v1" if provider == "openai" else None,
                         reasoning="none"))
    m = b.model("reasoning")
    assert type(m).__name__ == cls and b.model("reasoning") is m
    ms = b.model_settings()
    assert ms["temperature"] == 0 and ms["max_tokens"] == 4000
    if provider == "openrouter":
        assert ms["extra_body"] == {"reasoning": {"enabled": False}} and "openrouter.ai" in str(m.client.base_url)


def test_settings_force_fake_and_validation(monkeypatch):
    monkeypatch.setenv("MISTABRA_PROVIDER", "anthropic")
    monkeypatch.setenv("MISTABRA_API_KEY", "k")
    s = Settings.from_env()
    assert not s.uses_real_llm and s.model == "claude-sonnet-4-5"          # MISTABRA_FORCE_FAKE is set by conftest
    with pytest.raises(ValueError):
        Settings(reasoning="a lot")


def test_dotenv_loaded_from_parent_without_overriding(tmp_path, monkeypatch):
    from mistabra.core.settings import load_dotenv
    (tmp_path / ".env").write_text("# comment\nMISTABRA_T_A=one   # trailing\nexport MISTABRA_T_B='two words'\nMISTABRA_T_C=x\n", encoding="utf-8")
    sub = tmp_path / "a" / "b"
    sub.mkdir(parents=True)
    monkeypatch.setenv("MISTABRA_T_C", "kept")
    for k in ("MISTABRA_T_A", "MISTABRA_T_B"):
        monkeypatch.delenv(k, raising=False)
    assert load_dotenv(sub) == tmp_path / ".env"
    import os
    assert (os.environ["MISTABRA_T_A"], os.environ["MISTABRA_T_B"], os.environ["MISTABRA_T_C"]) == ("one", "two words", "kept")
    for k in ("MISTABRA_T_A", "MISTABRA_T_B"):
        monkeypatch.delenv(k)


def test_key_belongs_to_the_provider(monkeypatch):
    from mistabra.core.settings import _key_for
    env = {"OPENAI_API_KEY": "sk-openai", "ANTHROPIC_API_KEY": "sk-ant", "OPENROUTER_API_KEY": "sk-or"}
    assert _key_for("openrouter", env) == ("OPENROUTER_API_KEY", "sk-or")
    assert _key_for("anthropic", env) == ("ANTHROPIC_API_KEY", "sk-ant")
    assert _key_for("openrouter", {"OPENAI_API_KEY": "sk-openai"}) == (None, None)       # never another service's key
    assert _key_for("openai", {**env, "MISTABRA_API_KEY": "explicit"}) == ("MISTABRA_API_KEY", "explicit")


def test_gateway_is_safe_from_many_threads():
    from concurrent.futures import ThreadPoolExecutor
    g = _gw(FakeProvider())
    with ThreadPoolExecutor(16) as ex:
        outs = list(ex.map(lambda i: g.call("radar.derive", {"risk_text": f"r{i % 5}"}), range(40)))
    assert len(outs) == 40 and g.stats["calls"] + g.stats["cached"] == 40


def test_call_log_records_why_answers_were_sent_back(tmp_path):
    import json as _j
    state = {"n": 0}

    def flaky(d):
        state["n"] += 1
        return {"radars": [42]} if state["n"] == 1 else {"radars": [{"query": "someone watches a building"}]}
    log = tmp_path / "calls.jsonl"
    g = Gateway(Settings(force_fake=True, call_log=log), FakeProvider({"radar.derive": flaky}))
    g.call("radar.derive", {"risk_text": "r"})
    row = _j.loads(log.read_text(encoding="utf-8").splitlines()[0])
    assert row["retries"] == 1 and row["retry_reasons"] and "radars" in row["retry_reasons"][0]


def test_identical_concurrent_requests_reach_the_provider_once():
    import threading as _t
    import time as _time
    from concurrent.futures import ThreadPoolExecutor

    def slow(d):
        _time.sleep(0.2)
        return {"radars": [{"query": "someone watches a building"}]}
    p = FakeProvider({"radar.derive": slow})
    g = _gw(p)
    with ThreadPoolExecutor(8) as ex:
        outs = list(ex.map(lambda _: g.call("radar.derive", V), range(8)))
    assert len(outs) == 8 and p.calls.count("radar.derive") == 1 and g.stats["calls"] == 1 and g.stats["cached"] == 7


def test_settings_reject_out_of_range_values():
    import pytest as _p
    for bad in ({"proposed_weight": 1.5}, {"signal_floor": -0.1}, {"max_earlier": 0}, {"temperature": 3.0}):
        with _p.raises(ValueError):
            Settings(force_fake=True, **bad)


def test_max_calls_stops_further_model_calls():
    import pytest as _p
    from mistabra.core.llm import LLMBudgetError
    g = Gateway(Settings(force_fake=True, max_calls=2), FakeProvider())
    for i in range(2):
        g.call("radar.derive", {"risk_text": f"r{i}"})
    g.call("radar.derive", {"risk_text": "r0"})            # a cache hit is free
    with _p.raises(LLMBudgetError):
        g.call("radar.derive", {"risk_text": "r9"})


def test_call_log_is_read_from_the_environment(monkeypatch, tmp_path):
    from mistabra.core import Settings
    monkeypatch.setenv("MISTABRA_CALL_LOG", str(tmp_path / "calls.jsonl"))
    monkeypatch.setenv("MISTABRA_FAILURE_LOG", str(tmp_path / "failures.jsonl"))
    s = Settings.from_env()
    assert s.call_log == tmp_path / "calls.jsonl" and s.failure_log == tmp_path / "failures.jsonl"


def test_a_log_variable_may_name_a_folder_one_file_per_run(tmp_path, monkeypatch):
    from mistabra.core.settings import Settings
    monkeypatch.setenv("MISTABRA_CALL_LOG", str(tmp_path / "logs"))
    monkeypatch.setenv("MISTABRA_FAILURE_LOG", str(tmp_path / "f.jsonl"))
    s = Settings.from_env()
    assert s.call_log.parent == tmp_path / "logs" and s.call_log.name.startswith("calls-") and s.call_log.suffix == ".jsonl"
    assert s.failure_log == tmp_path / "f.jsonl"            # a file name: appended to, as before


def test_cache_key_separates_thinking_levels(tmp_path):
    """v0.8.1: a cached answer given without thinking must not be reused when thinking is on."""
    from mistabra.core import Settings
    from mistabra.core.llm.gateway import Gateway
    from mistabra.core.llm.fake import FakeProvider
    from mistabra.core.llm.prompts import PROMPTS
    cache = tmp_path / "c.sqlite"
    v = {"risk_text": "r"}
    a = Gateway(Settings(provider="fake", cache_path=cache), FakeProvider())
    a.call("radar.derive", v)
    b = Gateway(Settings(provider="fake", cache_path=cache, reasoning="low"), FakeProvider())
    b.call("radar.derive", v)
    c = Gateway(Settings(provider="fake", cache_path=cache, reasoning="none"), FakeProvider())
    c.call("radar.derive", v)
    assert (a.stats["cached"], b.stats["cached"], c.stats["cached"]) == (0, 0, 1)


def test_no_output_schema_uses_oneOf():
    """v0.8.3: Anthropic's structured output rejects 'oneOf'; every prompt's schema writes unions as anyOf."""
    import json
    from pydantic import TypeAdapter
    from pydantic_ai.tools import GenerateToolJsonSchema
    from mistabra.core.llm.prompts import PROMPTS
    for p in PROMPTS.values():
        s = json.dumps(TypeAdapter(p.schema).json_schema(schema_generator=GenerateToolJsonSchema))
        assert "oneOf" not in s, p.id


@pytest.fixture
def local_model(monkeypatch):
    """A tiny OpenAI-compatible server on this machine, with kept-alive connections: the network path without a provider."""
    import json
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            call = {"id": "c1", "type": "function", "function": {"name": body["tools"][0]["function"]["name"], "arguments": '{"radars": [{"query": "q"}]}'}}
            out = json.dumps({"id": "x", "object": "chat.completion", "created": 1, "model": "m", "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                              "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {"role": "assistant", "content": None, "tool_calls": [call]}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a): ...
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def test_several_cores_in_one_program_can_all_reach_the_model(local_model):
    """Cores may share a provider, and so its HTTP client (the property checks do). With one event loop per Core, the second one
    to reuse a kept-alive connection failed ("bound to a different event loop", 2026-12-27)."""
    from concurrent.futures import ThreadPoolExecutor

    from mistabra.core import Core
    settings = [Settings(provider="openai", model="m", api_key="k", base_url=local_model, cache_salt=str(i)) for i in range(4)]
    first = Core(settings[0])
    cores = [first, Core(settings[1], provider=first.provider), Core(settings[2], provider=first.provider), Core(settings[3])]
    ask = lambda n: cores[n % 4].gw.call("radar.derive", {"risk_text": f"r{n}"}).radars[0].query
    assert [ask(n) for n in range(9)] == ["q"] * 9
    with ThreadPoolExecutor(9) as ex:
        assert list(ex.map(ask, range(9, 36))) == ["q"] * 27


def test_objects_sent_as_strings_are_decoded_and_empty_ones_mean_not_given():
    """Qwen 3.5 through OpenRouter sends nested objects and lists as strings (from a real failure log)."""
    import json

    from mistabra.core.llm.prompts import Out

    class Inner(Out):
        value: float

    class Outer(Out):
        items: list[Inner]
        extra: Inner | None = None
    x = Outer.model_validate({"items": json.dumps([{"value": 0.5}, json.dumps({"value": 1})]), "extra": ""})
    assert [i.value for i in x.items] == [0.5, 1.0] and x.extra is None
