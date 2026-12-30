"""The new ontology beside the present engine, on the same scenarios and the same model (step 5 of the change plan).

    python -m testbed.compare                        # offline stand-in: shows the flow only
    python -m testbed.compare --live                 # with the model configured in MISTABRA_*
    python -m testbed.compare --live --main FILE     # takes main's part from an earlier report: main does not change, so pay for it only once
    python -m testbed.compare --live --repeat 3      # three independent runs: one alone swings too much to decide anything
    python -m testbed.compare --live --work DIR      # keeps every answer in DIR: a run that was stopped continues where it was

"main" is the engine behind `Core.assess` and `Casebook`; the ontology branch does not change it, so both run from one copy of the code.
Fourteen scenarios, chosen before the first run. The gates, set in the change plan. The new version must:
  causes       find at least as many missing causes as main (the same mechanism, as judged by the testbed's grader)
  alarms       raise no false alarm in the control cases: no new hypothesis at 0.5 or more that also stands out from its baselines
  look-alikes  give the ordinary look-alikes of the community-safety set less than its weak signals, in at least 9 of 10 pairs
  refuted      put every refuted hypothesis below every supported one
  calls        make at most 1.5 times as many model calls
  chain        cold store: one joined hypothesis names and accounts for the door, the compressor and the logger (left over from step 4)
"""
from __future__ import annotations

import argparse
import dataclasses
import gzip
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mistabra
from mistabra.core import Core, Settings
from mistabra.core.llm.base import LLMAuthError, LLMBudgetError, LLMError
from mistabra.ontology import Observation
from mistabra.ontology.observe import observe, study

from . import grader
from .generate import CHAIN_FACTS, CHAIN_WORDS, case
from .harness import run_scenario
from .metrics import from_analyst
from .scenario import Scenario, discover
from .verdict import verdict, with_verdict

HERE = Path(__file__).resolve().parent
CAUSES = ("cold_store_chain", "miss_09", "miss_13", "miss_17")
CONTROLS = ("miss_ctrl_01", "miss_ctrl_04", "flood_control", "noise_drift")
STATED = ("conj_02", "conj_05", "conj_ctrl_01", "conj_ctrl_02")          # a hypothesis stated by the analyst: two refuted, two supported
SCENARIOS = ("community_safety", *CAUSES, *CONTROLS, "flood_conjunction", *STATED)
HIGH = 0.5                                 # a hypothesis this strong would get the analyst's attention
PRICES = {"qwen/qwen3.5-27b": (0.195, 1.56)}         # dollars per million tokens in and out, OpenRouter, December 2026


# ---------------------------------------------------------------- the same record from both versions
def run_main(core: Core, sc: Scenario) -> dict:
    """What `main` does with the scenario. The testbed's own extra questions (each episode alone) are left out: they would add calls."""
    r = run_scenario(core, sc.model_copy(update={"final": {}}), log=lambda *_: None)
    hyps = [{"id": k, "text": h["claim"], "strength": h["standing"] or 0.0, "working": True, "analyst": from_analyst(r, h), "for": h["facts"], "label": "",
             "joined": bool(h["joins"])} for k, h in r.hypotheses.items() if h["status"] not in ("superseded", "rejected")]
    signals = {}
    for s in r.steps:
        got = [(g.score, g.claim) for g in s.groups if g.stance == "supports" and g.risk == s.expect.get("risk", g.risk)]
        v, on = max(got, default=(0.0, ""))
        signals[s.episode_id] = {"value": v, "group": 0.0, "on": on}
    return {"hypotheses": hyps, "signals": signals, "failed": [f"{s.label}: {s.error}" for s in r.steps if s.error], "timeline": []}


def run_new(core: Core, sc: Scenario) -> dict:
    j = case([d.model_dump() for d in sc.mission.documents], [{"id": r.id, "text": r.text.strip(), "kind": "objective" if r.polarity == "positive" else "risk"}
                                                             for r in sc.mission.active_risks])
    j.add("thresholds_set", by="testbed", thresholds=core.settings.thresholds())
    given = [h for h in sc.operational.hypotheses if h.role == "primary" and h.status != "rejected"]
    for h in given:
        j.add("hypothesis_added", by="analyst", hypothesis={"id": h.id, "text": h.claim})
    study(j, core.gw, tuple(h.id for h in given))
    signals, failed = {}, []
    for s in sc.steps:
        e = s.episode
        about = (s.hypothesis,) if isinstance(s.hypothesis, str) else ()
        try:
            observe(j, core.gw, Observation(id=e.id, text=e.text, source=e.source, credibility=e.credibility, occurred=e.occurred),
                    about=about, by="analyst" if about else None)
        except (LLMAuthError, LLMBudgetError):
            raise
        except LLMError as x:
            failed.append(f"{s.label}: {str(x)[:200]}")
        st, best = j.state, {"value": 0.0, "group": 0.0, "on": ""}          # as it is when the observation has just come in, as for main
        for r in ([s.expect["risk"]] if s.expect.get("risk") else st.risks):
            for h in st.of_kind(r, "working"):
                for x in st.signals(h) if st.effect(h, r).value > 0 else ():
                    if e.id in x.observations and x.from_group:
                        best["group"] = max(best["group"], x.value)
                    elif e.id in x.observations and x.value > best["value"]:
                        best.update(value=x.value, on=st.hypotheses[h].text)
        signals[e.id] = best
    st = j.state
    came_from = {e.data["replacement"]["new"]: e.data["replacement"]["old"] for e in j.events if e.kind == "replacement_proposed"}
    wrote = {e.data["hypothesis"]["id"]: e.by for e in j.events if e.kind == "hypothesis_added"}

    def analysts(h, hops=0):
        return wrote[h] != "mistabra" or hops < 10 and bool(came_from.get(h)) and all(analysts(o, hops + 1) for o in came_from[h])
    joined = {e.data["new"] for e in j.events if e.kind == "replacement_done"}
    hyps = []
    for h in st.hypotheses.values():
        if h.status == "rejected":
            continue
        labels = [st.compare(h.id, r).label for r in st.risks if st.kind(h.id, r) == "working"]
        hyps.append({"id": h.id, "text": h.text, "strength": round(st.strength(h.id), 3), "working": bool(labels), "analyst": analysts(h.id),
                     "for": list(st.side(h.id).accounts_for), "label": "stands out" if "stands out" in labels else labels[0] if labels else "",
                     "joined": h.id in joined, "waiting": h.id in st.replacements})
    return {"hypotheses": hyps, "signals": signals, "failed": failed, "timeline": j.timeline()}


RUN = {"main": run_main, "new": run_new}


# ---------------------------------------------------------------- running
def _asked(log: Path, since: int = 0) -> list[dict]:
    """The different questions of the run that began at byte `since` of the log, each as it was answered. An answer from the cache counts,
    since a run from scratch would have to pay for it. What only an earlier run asked, with other prompts in the same folder, does not."""
    if not log.exists():
        return []
    raw = log.read_bytes()
    paid = {}
    for line in raw.decode("utf-8").splitlines():
        c = json.loads(line)
        if not c["cached"]:
            paid[c["prompt"]] = c
    asked = dict.fromkeys(json.loads(line)["prompt"] for line in raw[since:].decode("utf-8").splitlines())
    return [paid[p] for p in asked if p in paid]


def _used(asked: list[dict]) -> dict:
    out = {"calls": len(asked), "in": 0, "out": 0, "tasks": {}}
    for c in asked:
        t = c.get("tokens") or {}
        out["in"] += t.get("in") or 0
        out["out"] += t.get("out") or 0
        out["tasks"][c["task"]] = out["tasks"].get(c["task"], 0) + 1
    return out


def collect(settings: Settings, work: Path, only=(), jobs: int = 4, log=print, core=Core, earlier: dict | None = None) -> dict:
    """Both versions on every scenario. Each run has its own file of answers, so its calls are counted exactly."""
    work.mkdir(parents=True, exist_ok=True)
    by_id = {sc.id: sc for sc in discover(include_private=False)}
    todo = [(sid, v) for sid in SCENARIOS if not only or any(o in sid for o in only) for v in RUN if v != "main" or earlier is None]
    t0, stop, done = time.time(), [], []

    def one(job):
        sid, v = job
        if stop:
            return None
        calls = work / f"{v}-{sid}-calls.jsonl"
        since = calls.stat().st_size if calls.exists() else 0
        c = core(dataclasses.replace(settings, cache_path=work / f"{v}-{sid}.sqlite", call_log=calls))
        try:
            r = RUN[v](c, by_id[sid])
        except (LLMAuthError, LLMBudgetError) as e:
            stop.append(str(e))
            return None
        except LLMError as e:
            r = {"hypotheses": [], "signals": {}, "failed": [f"stopped: {str(e)[:200]}"], "timeline": []}
        asked = _asked(calls, since)
        r["used"] = _used(asked)
        with gzip.open(work / f"{v}-{sid}-asked.jsonl.gz", "wt", encoding="utf-8") as f:     # every question and answer, for finding out why
            f.writelines(json.dumps({"run": f"{v}-{sid}", **x}, ensure_ascii=False) + "\n" for x in asked)
        done.append(job)
        log(f"[{len(done)}/{len(todo)}] {sid}, {v}: {r['used']['calls']} calls, {len(r['hypotheses'])} hypotheses"
            f"{', INCOMPLETE' if r['failed'] else ''}  [{time.time() - t0:.0f} s]")
        return {"scenario": sid, "version": v, **r}
    with ThreadPoolExecutor(max(1, jobs)) as ex:
        runs = [r for r in ex.map(one, todo) if r is not None]
    if stop:
        raise SystemExit(f"Stopped: {stop[0]}\nAnswers so far are kept; run it again to continue.")
    out = {v: {r["scenario"]: r for r in runs if r["version"] == v} for v in RUN}
    if earlier is not None:
        out["main"] = {sid: earlier[sid] for sid in out["new"]}
    return {"runs": out, "seconds": round(time.time() - t0)}


# ---------------------------------------------------------------- judging: the same rules for both versions
def judge(runs: dict, grade) -> dict:
    """`runs`: what one version made of each scenario."""
    by_id = {sc.id: sc for sc in discover(include_private=False)}
    own = lambda r: [h for h in r["hypotheses"] if h["working"] and not h["analyst"]]
    rank = {"same": 2, "partial": 1, "different": 0}
    causes = []
    for sid in (s for s in CAUSES if s in runs):
        final, hs = by_id[sid].final, own(runs[sid])
        grades = grade([final["missing"], *final.get("alternatives", [])], [h["text"] for h in hs], final.get("decoy")) if hs else []
        best = max(zip(grades, hs), key=lambda x: (rank[x[0]], x[1]["strength"]), default=("different", None))
        causes.append({"scenario": sid, "expected": " ".join(final["missing"].split()), "grade": best[0], "found": best[0] == "same",
                       "best": best[1], "noticed": best[0] == "same" and best[1]["strength"] >= HIGH and best[1]["label"] in ("", "stands out")})
    controls = []
    for sid in (s for s in CONTROLS if s in runs):
        strong = [h for h in own(runs[sid]) if h["strength"] >= HIGH]
        alarms = [h for h in strong if h["label"] in ("", "stands out", "no baselines yet")]
        controls.append({"scenario": sid, "alarms": alarms, "strong": [h for h in strong if h not in alarms],
                         "peak": max((h["strength"] for h in own(runs[sid])), default=0.0)})
    signals, pairs = [], []
    if "community_safety" in runs:
        for s in by_id["community_safety"].steps:
            if s.expect.get("band"):
                got = runs["community_safety"]["signals"].get(s.episode.id, {"value": 0.0, "group": 0.0, "on": ""})
                signals.append({"id": s.label, "text": s.episode.text, "band": s.expect["band"], "look_alike": bool(s.expect.get("hard_negative")), **got})
        look = [s for s in signals if s["look_alike"]]
        pairs = lambda band: [(a["id"], b["id"], (a["value"] > b["value"]) + 0.5 * (a["value"] == b["value"])) for a in signals if a["band"] == band for b in look]
        pairs = {band: pairs(band) for band in ("weak", "strong")}
    stated = {sid: next((h["strength"] for h in runs[sid]["hypotheses"] if h["id"] == "H1"), 0.0) for sid in STATED if sid in runs}
    flood = [h["strength"] for sid in ("flood_conjunction",) if sid in runs for h in own(runs[sid]) if len(h["for"]) == 2]
    return {"causes": causes, "controls": controls, "signals": signals, "pairs": pairs, "stated": stated, "flood": max(flood, default=0.0),
            "calls": sum(r["used"]["calls"] for r in runs.values()), "in": sum(r["used"]["in"] for r in runs.values()), "out": sum(r["used"]["out"] for r in runs.values()),
            "failed": [f"{sid}: {f}" for sid, r in runs.items() for f in r["failed"]]}


def won(pairs: list) -> float:
    return sum(p[2] for p in pairs)


def gates(a: dict, b: dict, runs: dict) -> dict:
    """a: main, b: new. Only the gates whose scenarios were run."""
    out = {}
    if b["causes"]:
        out["causes"] = sum(c["found"] for c in b["causes"]) >= sum(c["found"] for c in a["causes"])
    if b["controls"]:
        out["alarms"] = not any(c["alarms"] for c in b["controls"])
    if b["pairs"]:
        out["look-alikes"] = won(b["pairs"]["weak"]) >= 0.9 * len(b["pairs"]["weak"])
    low, high = ([v for k, v in b["stated"].items() if ("ctrl" in k) == c] for c in (False, True))
    if low and high:
        out["refuted"] = max(low) < min(high)
    out["calls"] = b["calls"] <= 1.5 * a["calls"]
    if "cold_store_chain" in runs["new"]:
        out["chain"] = any(h["joined"] and CHAIN_FACTS <= set(h["for"]) and all(w in h["text"].lower() for w in CHAIN_WORDS)
                           for h in runs["new"]["cold_store_chain"]["hypotheses"])
    return out


def measure(settings: Settings, work: Path, only=(), jobs: int = 4, log=print, core=Core, grade=None, earlier: dict | None = None,
            graded: list | None = None) -> dict:
    got = collect(settings, work, only, jobs, log, core, earlier)
    if grade is None:
        grade = grader.model(core(dataclasses.replace(settings, cache_path=work / "grader.sqlite", call_log=None)).gw) if settings.uses_real_llm else grader.lexical()
    a, b = (judge(got["runs"][v], grade) for v in ("main", "new"))
    if graded:                             # main's causes were graded before: the grader does not always answer the same, so they are not graded again
        a["causes"] = [c for c in graded if c["scenario"] in got["runs"]["main"]]
    return {**got, "main": a, "new": b, "gates": gates(a, b, got["runs"]), "complete": not b["failed"]}


# ---------------------------------------------------------------- report
def markdown(m: dict, head: str, model: str = "") -> str:
    cell = lambda s: re.sub(r"\s+", " ", str(s)).replace("|", "/")
    a, b, g = m["main"], m["new"], m["gates"]
    ok = lambda k: "passed" if g[k] else "**not passed**"
    both = lambda f: f"{f(a)} | {f(b)}"
    out = ["# The new ontology compared with main (step 5 of the change plan)", "", head, ""]
    if not m["complete"]:
        out += ["**Not complete: some questions to the new version failed, so do not read the gates yet. Run it again; answers already given are kept.**", "",
                *[f"- {cell(f)}" for f in b["failed"][:10]], ""]
    if a["failed"]:                        # main asks one long question; a cut-off answer costs it the whole observation, again and again
        out += [f"main gave no usable answer for {len(a['failed'])} observations, after three more attempts each: "
                + ", ".join(cell(f).split(": ")[1] for f in a["failed"]) + ". Its figures leave them out, its calls too.", ""]
    out += ["| | main | new | Gate for the new version | |", "| --- | --- | --- | --- | --- |"]
    if "causes" in g:
        out += [f"| Missing causes found | {both(lambda x: '%d of %d' % (sum(c['found'] for c in x['causes']), len(x['causes'])))} | at least as many | {ok('causes')} |",
                f"| … and strong enough to be noticed ({HIGH} or more, stands out) | {both(lambda x: sum(c['noticed'] for c in x['causes']))} | | |"]
    if "alarms" in g:
        out += [f"| Control cases with a false alarm | {both(lambda x: '%d of %d' % (sum(bool(c['alarms']) for c in x['controls']), len(x['controls'])))} | none | {ok('alarms')} |"]
    if "look-alikes" in g:
        out += [f"| Weak signals above ordinary look-alikes, pairs | {both(lambda x: '%g of %d' % (won(x['pairs']['weak']), len(x['pairs']['weak'])))} | 9 of 10 | {ok('look-alikes')} |",
                f"| Strong signals above ordinary look-alikes, pairs | {both(lambda x: '%g of %d' % (won(x['pairs']['strong']), len(x['pairs']['strong'])))} | | |"]
    if "refuted" in g:
        out += ["| Refuted hypotheses | " + both(lambda x: ", ".join(f"{v:.2f}" for k, v in x["stated"].items() if "ctrl" not in k)) + f" | all below the supported ones | {ok('refuted')} |",
                "| Supported hypotheses | " + both(lambda x: ", ".join(f"{v:.2f}" for k, v in x["stated"].items() if "ctrl" in k)) + " | | |"]
    out += [f"| Model calls | {both(lambda x: x['calls'])} ({b['calls'] / max(1, a['calls']):.1f} times) | at most 1.5 times | {ok('calls')} |",
            f"| Tokens read and written | {both(lambda x: '%d and %d thousand' % (x['in'] / 1000, x['out'] / 1000))} | | |"]
    if model in PRICES:
        p = PRICES[model]
        out += [f"| Cost | {both(lambda x: '$%.2f' % ((x['in'] * p[0] + x['out'] * p[1]) / 1e6))} | | |"]
    if "chain" in g:
        out += [f"| Cold store: one joined hypothesis names the whole chain | | {'yes' if g['chain'] else 'no'} | yes | {ok('chain')} |"]
    if "flood_conjunction" in m["runs"]["new"]:
        out += [f"| Flood pair: strongest hypothesis that rests on both facts | {both(lambda x: '%.2f' % x['flood'])} | (0.40 counts as strong) | |"]
    out += ["", "## Missing causes", ""]
    for c, d in zip(a["causes"], b["causes"]):
        out += [f"**{c['scenario']}** expected: {cell(c['expected'])}", ""]
        out += [f"- {v}: {x['grade']}" + (f", {x['best']['strength']:.2f}{', ' + x['best']['label'] if x['best']['label'] else ''}: {cell(x['best']['text'])}" if x["best"] else "")
                for v, x in (("main", c), ("new", d))] + [""]
    out += ["## Control cases", "", "| Scenario | main: highest | new: highest | False alarms, and strong hypotheses held back by a baseline |", "| --- | --- | --- | --- |"]
    for c, d in zip(a["controls"], b["controls"]):
        said = [f"{v} ALARM {h['strength']:.2f}: {cell(h['text'])}" for v, x in (("main", c), ("new", d)) for h in x["alarms"]]
        said += [f"new, {h['label']} {h['strength']:.2f}: {cell(h['text'])}" for h in d["strong"]]
        out.append(f"| {c['scenario']} | {c['peak']:.2f} | {d['peak']:.2f} | {'<br>'.join(said) or 'none'} |")
    if b["signals"]:
        out += ["", "## Community safety: the signal of each observation, when it came in", "",
                "In brackets: together with other observations, if that is more.", "", "| | Labelled | main | new | Observation | New: signal for |", "| --- | --- | --- | --- | --- | --- |"]
        order = {"none": 0, "weak": 1, "strong": 2}
        for s, t in sorted(zip(a["signals"], b["signals"]), key=lambda x: (order[x[0]["band"]], not x[0]["look_alike"], x[0]["id"])):
            more = f" ({t['group']:.2f})" if t["group"] > t["value"] else ""
            out.append(f"| {s['id']} | {'look-alike' if s['look_alike'] else s['band']} | {s['value']:.2f} | {t['value']:.2f}{more} | {cell(s['text'])} | {cell(t['on'])} |")
    out += ["", "## Calls", "", "| Scenario | main | new |", "| --- | --- | --- |"]
    out += [f"| {sid} | {r['used']['calls']} | {m['runs']['new'][sid]['used']['calls']} |" for sid, r in m["runs"]["main"].items() if sid in m["runs"]["new"]]
    out += ["", "## Hypotheses at the end, new version", ""]
    for sid, r in m["runs"]["new"].items():
        out += [f"### {sid}", "", *[f"- {h['id']} {h['strength']:.2f} {'[' + h['label'] + ']' if h['working'] else '[baseline]'}{' [waits for approval]' if h.get('waiting') else ''} "
                                    f"{cell(h['text'])} ({', '.join(x.split('-')[-1] for x in h['for']) or 'nothing'})"
                                    for h in sorted(r["hypotheses"], key=lambda h: (not h["working"], -h["strength"]))], ""]
    return "\n".join(out) + "\n"


CHECKS = {"causes": "Missing causes found, at least as many as main", "alarms": "No false alarm in the control cases",
          "look-alikes": "Weak signals above ordinary look-alikes, 9 of 10 pairs", "refuted": "Refuted hypotheses below supported ones",
          "calls": "At most 1.5 times as many calls", "chain": "Cold store: one joined hypothesis names the whole chain"}


def together(ms: list[dict]) -> str:
    """Several runs side by side. A check counts as passed when most runs pass it, except that no run may raise a false alarm."""
    n, show = len(ms), {
        "causes": lambda m: f"{sum(c['found'] for c in m['new']['causes'])} (main {sum(c['found'] for c in m['main']['causes'])})",
        "alarms": lambda m: str(sum(bool(c["alarms"]) for c in m["new"]["controls"])),
        "look-alikes": lambda m: f"{won(m['new']['pairs']['weak']):g} of {len(m['new']['pairs']['weak'])}",
        "refuted": lambda m: " / ".join(", ".join(f"{v:.2f}" for k, v in m["new"]["stated"].items() if ("ctrl" in k) == c) for c in (False, True)),
        "calls": lambda m: f"{m['new']['calls']} (main {m['main']['calls']})", "chain": lambda m: "yes" if m["gates"]["chain"] else "no"}
    out = [f"# The new ontology compared with main, {n} runs", ""]
    if bad := [k for k, m in enumerate(ms, 1) if not m["complete"]]:
        out += [f"**Not complete: some questions failed in run {', '.join(map(str, bad))}. Run it again; answers already given are kept.**", ""]
    out += ["| Check | " + " | ".join(f"Run {k}" for k in range(1, n + 1)) + " | Runs that passed | |", "| --- |" + " --- |" * (n + 2)]
    for g in ms[0]["gates"]:
        ok = sum(m["gates"][g] for m in ms)
        out.append(f"| {CHECKS[g]} | " + " | ".join(show[g](m) for m in ms) + f" | {ok} of {n} | {'passed' if (ok == n if g == 'alarms' else ok > n / 2) else '**not passed**'} |")
    sig = [{s["id"]: s for s in m["new"]["signals"]} for m in ms]
    weak = [s for s in ms[0]["new"]["signals"] if s["band"] == "weak"]
    if weak:
        out += ["", "| Weak signal | " + " | ".join(f"Run {k}" for k in range(1, n + 1)) + " |", "| --- |" + " --- |" * n]
        out += [f"| {s['id']}: {s['text'].strip()} | " + " | ".join(f"{x[s['id']]['value']:.2f}" + (f" ({x[s['id']]['group']:.2f})" if x[s['id']]["group"] > x[s['id']]["value"] else "") for x in sig) + " |" for s in weak]
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true", help="use the model configured in MISTABRA_*")
    ap.add_argument("--only", action="append", default=[], help="scenarios whose id contains this text (repeatable)")
    ap.add_argument("--work", help="folder that keeps the answers, so that a stopped run continues (default: a new one in testbed/reports)")
    ap.add_argument("--repeat", type=int, default=1, help="independent runs of the new version (default 1)")
    ap.add_argument("--main", help="JSON report (or testbed/data/main_*.json) to take main's part from")
    ap.add_argument("--jobs", type=int, default=4, help="scenarios at the same time (default 4)")
    ap.add_argument("--max-calls", type=int, default=600, help="stop when one scenario in one version needs more calls than this (default 600)")
    a = ap.parse_args(argv)
    reports = HERE / "reports"
    stamp = time.strftime("%Y%m%d-%H%M%S")
    work = Path(a.work) if a.work else reports / f"{stamp}-compare"
    s = Settings.from_env(max_calls=a.max_calls, **({} if a.live else {"force_fake": True}))
    if a.live and not s.uses_real_llm:
        raise SystemExit("--live needs a configured model (MISTABRA_* variables or .env)")
    earlier, graded = None, None
    if a.main:
        d = json.loads(Path(a.main).read_text(encoding="utf-8"))
        if a.live and d["model"] != s.model:
            raise SystemExit(f"{a.main} was made with {d['model']}, not {s.model}: both versions need the same model")
        earlier, graded = d["runs"]["main"], d.get("causes") or (d.get("main") or {}).get("causes")
    works = [work / f"run{k}" for k in range(1, a.repeat + 1)] if a.repeat > 1 else [work]

    def one(k):
        say = (lambda t: print(f"run {k + 1}: {t}")) if a.repeat > 1 else print
        return {"model": s.model if a.live else "offline", **measure(dataclasses.replace(s, cache_salt=f"run{k + 1}" if k else ""), works[k], a.only,
                                                                     a.jobs, log=say, earlier=earlier, graded=graded)}
    with ThreadPoolExecutor(a.repeat) as ex:
        ms = list(ex.map(one, range(a.repeat)))
    reports.mkdir(exist_ok=True)
    texts = [markdown(m, f"mistabra {mistabra.__version__}, model `{m['model']}`, {m['seconds']} s. Run {k} of {a.repeat}.", m["model"]) for k, m in enumerate(ms, 1)]
    top = together(ms) if a.repeat > 1 else texts[0]
    (reports / f"{stamp}-compare.md").write_text("\n".join([with_verdict(top), *(texts if a.repeat > 1 else [])]), encoding="utf-8")
    (reports / f"{stamp}-compare.json").write_text(json.dumps(ms if a.repeat > 1 else ms[0], ensure_ascii=False, indent=1), encoding="utf-8")
    if a.live:
        with gzip.open(reports / f"{stamp}-compare-calls.jsonl.gz", "wt", encoding="utf-8") as f:
            for k, w in enumerate(works, 1):
                for p in sorted(w.glob("*-asked.jsonl.gz")):
                    with gzip.open(p, "rt", encoding="utf-8") as g:
                        f.writelines(json.dumps({"repeat": k, **json.loads(line)}, ensure_ascii=False) + "\n" for line in g)
    print((top if a.repeat > 1 else top[:top.index("## Missing causes")]) + f"\nReport: {reports / f'{stamp}-compare.md'}\n\n{verdict(top)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
