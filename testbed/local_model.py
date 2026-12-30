"""Run Mistabra on a model served on this machine's own GPU (vLLM), for instance in Google Colab. No provider, no cost per call.

    python -m testbed.local_model serve            # picks a build that fits the GPU, starts it, waits until it answers
    python -m testbed.local_model check            # asks it real Mistabra questions and measures the time per call
    python -m testbed.run --live --only cold_store # then anything that uses a model

`notebooks/mistabra_colab.ipynb` does these steps in Colab. vLLM is kept in its own environment, because it brings its own PyTorch.
Mistabra needs nothing special from the server: it is an OpenAI-compatible endpoint, and vLLM makes every answer follow the output
schema Mistabra asks for.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

PORT = 8000
VLLM_VERSION = "0.19.0"                           # needs >= 0.17 for Qwen 3.5; reported to match Colab's CUDA 12.8 (2026-07)


@dataclass(frozen=True)
class Build:
    model: str                                    # Hugging Face id
    gpu_gb: int                                   # the least GPU memory it needs, in GB as nvidia-smi reports it
    context: int                                  # tokens per request, prompt and answer together
    parallel: int                                 # requests served at once
    memory: float = 0.92                          # share of the GPU memory vLLM may use
    flags: tuple[str, ...] = ()                   # more vLLM flags this GPU needs
    fallback: "Build | None" = None               # tried when this one does not start or does not answer sensibly


# A T4 is too old for FlashAttention, so vLLM would pick FlashInfer, which compiles its code on the machine when it starts and often fails at
# that. Triton needs no such step. Eager mode skips one more compilation, for a little speed
T4 = ("--attention-backend", "TRITON_ATTN", "--enforce-eager")

# Qwen 3.5 27B is the model of the published measurements, so results stay comparable. Largest first.
BUILDS = (Build("Qwen/Qwen3.5-27B-FP8", 75, 32768, 24), Build("Qwen/Qwen3.5-27B-FP8", 38, 24576, 8),
          Build("Qwen/Qwen3.5-27B-GPTQ-Int4", 22, 16384, 4),
          # a T4 (15 GB): smaller models, to try things out. Their results say little about the 27B model. The first is the stronger one; nobody
          # has reported it on a T4 yet. The second is known to run there
          Build("apolo13x/Qwen3.5-9B-quantized.w4a16", 14, 16384, 4, 0.88, T4, Build("Qwen/Qwen3-8B-AWQ", 14, 16384, 4, 0.88, T4)))


def gpu() -> tuple[str, int]:
    """Name and memory (GB) of the first GPU; ('', 0) without one."""
    if not shutil.which("nvidia-smi"):
        return "", 0
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    if "," not in out:
        return "", 0
    name, mb = out.splitlines()[0].rsplit(",", 1)
    return name.strip(), round(int(mb) / 1024)


def pick(gb: int, model: str | None = None) -> Build:
    """The best build for this much GPU memory. Another model can be asked for by its Hugging Face id: it gets the same limits."""
    fit = next((b for b in BUILDS if gb >= b.gpu_gb), None)
    if fit is None:
        raise SystemExit(f"{f'This GPU has only {gb} GB' if gb else 'There is no GPU here (a TPU does not help: these builds need a GPU)'}. "
                         "In Colab choose a T4, or better an L4 or A100 (Runtime > Change runtime type).")
    return Build(model, fit.gpu_gb, fit.context, fit.parallel, fit.memory, fit.flags) if model else fit


def name(b: Build, thinking: bool = False) -> str:
    """What the server calls the model. Mistabra's cache and reports use this name, so it tells builds, and thinking on or off, apart."""
    return b.model + (":thinking" if thinking else "")


def command(b: Build, *, thinking: bool = False, vllm: str = "vllm") -> list[str]:
    cmd = [vllm, "serve", b.model, "--served-model-name", name(b, thinking), "--port", str(PORT), "--host", "127.0.0.1", "--max-model-len", str(b.context),
           "--max-num-seqs", str(b.parallel), "--gpu-memory-utilization", str(b.memory), "--language-model-only", "--generation-config", "vllm",
           # without these two, vLLM refuses the structured answers Mistabra asks for. The parser is the one for Qwen models
           "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder", *b.flags]
    # thinking on: the schema applies after the thinking. Off: no thinking at all, so nothing to separate
    return cmd + (["--reasoning-parser", "qwen3"] if thinking else ["--default-chat-template-kwargs", '{"enable_thinking": false}'])


def environment(b: Build, *, thinking: bool = False) -> dict[str, str]:
    """The MISTABRA_* variables that point Mistabra at the local server."""
    return {"MISTABRA_PROVIDER": "openai", "MISTABRA_BASE_URL": f"http://127.0.0.1:{PORT}/v1", "MISTABRA_API_KEY": "local",
            "MISTABRA_MODEL": name(b, thinking), "MISTABRA_FAST_MODEL": name(b, thinking), "MISTABRA_CONCURRENCY": str(b.parallel),
            "MISTABRA_MAX_TOKENS": str(b.context // 2) if thinking else "4000"}


def answers() -> bool:
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(f"http://127.0.0.1:{PORT}/health", timeout=3) as r:
            return r.status == 200
    except OSError:
        return False


def ask(b: Build, thinking: bool, question: str, **more) -> dict:
    """One question to the server; returns the answer's message. The first can take minutes on a small GPU, where code is still being compiled."""
    body = {"model": name(b, thinking), "temperature": 0, "max_tokens": 2000 if thinking else 100, "messages": [{"role": "user", "content": question}], **more}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=1200) as r:
        return json.loads(r.read())["choices"][0]["message"]


def sensible(b: Build, thinking: bool = False) -> bool:
    """A model that a GPU's number format does not suit starts normally and then writes nonsense."""
    try:
        return "paris" in (ask(b, thinking, "What is the capital of France? Answer with the name of the city only.").get("content") or "").lower()
    except (OSError, ValueError, KeyError, IndexError):
        return False


def structured(b: Build, thinking: bool = False) -> str:
    """Mistabra asks for every answer in a fixed structure. Returns what is wrong with such an answer, or nothing."""
    tool = {"type": "function", "function": {"name": "city", "description": "Report the city.", "parameters": {
        "type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"], "additionalProperties": False}}}
    try:
        m = ask(b, thinking, "What is the capital of France?", tools=[tool], tool_choice="required")
        args = json.loads(m["tool_calls"][0]["function"]["arguments"])
        return "" if isinstance(args.get("name"), str) else f"unexpected answer: {args}"
    except urllib.error.HTTPError as e:
        return f"{e}: {e.read().decode(errors='replace')[:500]}"
    except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
        return repr(e)


def running(group: int) -> bool:
    """Whether a process of this group still runs. One that has ended but was not collected yet holds nothing and does not count."""
    out = subprocess.run(["ps", "-A", "-o", "pgid=,stat="], capture_output=True, text=True).stdout
    return any(x.split()[0] == str(group) and not x.split()[1].startswith("Z") for x in out.splitlines() if len(x.split()) == 2)


def stop(p: subprocess.Popen) -> None:
    """Stop the server with the processes it started, so that the GPU memory is free again. One that does not leave when asked is ended."""
    for sig, tries in ((signal.SIGTERM, 60), (signal.SIGKILL, 20)):
        try:
            os.killpg(p.pid, sig)                 # the server leads a group of its own: nothing else is in it
        except ProcessLookupError:
            break
        for _ in range(tries):
            p.poll()
            if not running(p.pid):
                return
            time.sleep(0.5)
    p.poll()


def last_line(log: Path) -> str:
    lines = [x.strip() for x in log.read_text(errors="replace").replace("\r", "\n").splitlines() if x.strip()]
    return lines[-1][:220] if lines else "(its log is still empty)"


def cause(lines: list[str]) -> list[str]:
    """The lines of vLLM's log that say what went wrong. Its log ends with a general message; the reason stands above it, in the engine's lines."""
    engine = [x for x in lines if "EngineCore" in x and ("ERROR" in x or "Error" in x)]
    return engine[-30:] or lines[-40:]


def serve(b: Build, *, thinking: bool = False, vllm: str = "vllm", log: Path = Path("vllm.log"), wait: float = 2400, say=print) -> tuple[subprocess.Popen, Build]:
    """Start the server in the background and return it, with the build that runs, once it answers sensibly. If that fails, the fallback is
    tried; without one, the log says why."""
    if answers():
        raise SystemExit(f"Something already answers on port {PORT}. Stop it first (in Colab: Runtime > Restart session).")
    say(f"starting {b.model} ({b.context} tokens per request, {b.parallel} at once); the first time it also downloads the model")
    # vLLM looks for its helper programs on the path, where its own environment is not. Its sampler needs no code compiled on the machine
    env = os.environ | {"PATH": f"{Path(vllm).parent}{os.pathsep}{os.environ.get('PATH', '')}", "VLLM_USE_FLASHINFER_SAMPLER": "0"}
    with log.open("w") as f:
        p = subprocess.Popen(command(b, thinking=thinking, vllm=vllm), stdout=f, stderr=subprocess.STDOUT, start_new_session=True, env=env)
    t0 = last = time.time()

    def give_up(what: str):
        stop(p)
        why = cause(log.read_text(errors="replace").splitlines())
        if b.fallback is None:
            raise SystemExit(f"{what} From {log}:\n" + "\n".join(why))
        kept = log.with_name(f"{log.stem}-first{log.suffix}")
        shutil.copy(log, kept)
        say(f"{what} From its log:\n" + "\n".join(why[-8:]))
        say(f"Trying {b.fallback.model} instead. (The log of the first try is in {kept}.)")
        return serve(b.fallback, thinking=thinking, vllm=vllm, log=log, wait=wait, say=say)
    try:
        while not answers():
            if p.poll() is not None or time.time() - t0 > wait:
                return give_up(f"{b.model} did not start.")
            if time.time() - last > 60:
                last = time.time()
                say(f"  still starting ({int((last - t0) / 60)} min): {last_line(log)}")
            time.sleep(2)
    except KeyboardInterrupt:                     # the cell was stopped: leave nothing behind that holds the GPU
        stop(p)
        raise
    if not sensible(b, thinking):
        return give_up(f"{b.model} started, but does not answer sensibly on this GPU.")
    if wrong := structured(b, thinking):
        stop(p)
        raise SystemExit(f"{b.model} runs, but gives no structured answers, which Mistabra needs: {wrong}")
    say(f"ready after {int(time.time() - t0)} s: {b.model}")
    return p, b


def check(n: int = 16, say=print, limit: float = 180) -> dict:
    """Ask the model real questions (what follows from each of `n` observations of the testbed), as many at once as it serves. After `limit`
    seconds no new observation is started: enough to know the speed."""
    from concurrent.futures import ThreadPoolExecutor

    from mistabra.core import Core, Settings
    from mistabra.core.llm.base import LLMError

    from mistabra.ontology import Journal, Observation, observe

    from .properties import sample
    core = Core(Settings.from_env(cache_path=None, cache_salt=f"check{time.time()}"))
    if core.provider.name == "fake":
        raise SystemExit("No model is configured: set the MISTABRA_* variables first (see `environment`).")
    failed: list[str] = []
    done, last = 0, time.time()

    def one(item):
        nonlocal done, last
        if time.time() - t0 > limit:
            return
        sc, step = item
        try:
            j = Journal()
            j.add("risk_set", by="testbed", risk={"id": "r", "text": sc.mission.active_risks[0].text.strip()})
            observe(j, core.gw, Observation(id="O", text=step.episode.text, source=step.episode.source))
        except LLMError as e:
            failed.append(str(e)[:200])
        done += 1
        if time.time() - last > 20:
            last = time.time()
            say(f"  {done} observations done, {core.gw.stats['calls']} calls ({last - t0:.0f} s)")
    t0 = time.time()
    say(f"asking about up to {n} observations; no new one starts after {limit:.0f} s")
    with ThreadPoolExecutor(core.settings.concurrency) as ex:
        list(ex.map(one, sample(n, seed=1)))
    dt, calls = time.time() - t0, core.gw.stats["calls"]
    out = {"calls": calls, "failed": len(failed), "retries": core.gw.stats["retries"], "seconds": round(dt, 1),
           "seconds_per_call": round(dt / calls, 2) if calls else None}
    say(f"{calls} calls in {dt:.0f} s, {len(failed)} observations failed, {out['retries']} answers sent back")
    for f in failed[:3]:
        say("  " + f)
    if calls:
        say(f"at this speed, 115 calls (the support check) take about {115 * dt / calls / 60:.0f} minutes, 500 calls about {500 * dt / calls / 60:.0f}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["serve", "check", "env"])
    ap.add_argument("--model", help="another Hugging Face model id (default: Qwen 3.5 27B in the build that fits)")
    ap.add_argument("--thinking", action="store_true", help="let the model think before it answers: slower, perhaps better")
    ap.add_argument("--vllm", default=os.environ.get("VLLM", "vllm"), help="path of the vllm program")
    a = ap.parse_args(argv)
    if a.what == "check":
        r = check()
        return 1 if r["failed"] or not r["calls"] else 0
    card, gb = gpu()
    b = pick(gb, a.model)
    if a.what == "env":
        print("\n".join(f"{k}={v}" for k, v in environment(b, thinking=a.thinking).items()))
        return 0
    print(f"GPU: {card}, {gb} GB")
    _, used = serve(b, thinking=a.thinking, vllm=a.vllm)
    if used != b:
        print("Use these settings:\n" + "\n".join(f"{k}={v}" for k, v in environment(used, thinking=a.thinking).items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
