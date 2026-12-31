"""All scenarios, played from the first observation on, and judged by checks whose limits were set before the first run.

    python -m testbed.run                        # offline stand-in: shows the flow only
    python -m testbed.run --live                 # with the model configured in MISTABRA_*: 40 scenarios, 3,000 calls or so
    python -m testbed.run --live --set rest      # the 26 scenarios and the check on hidden requests that were not part of the first comparison
    python -m testbed.run --live --only miss_    # only scenarios whose id contains this text (repeatable)
    python -m testbed.run --live --repeat 3      # independent runs, side by side: one alone swings too much for a fine difference
    python -m testbed.run --live --work DIR      # keeps every answer in DIR: a run that was stopped continues where it was

What is checked, where the scenarios for it are played:
  causes       the cause the analyst missed is found (the same mechanism, as judged by the testbed's grader): at least 7 of 10 cases
  alarms       control cases: no new hypothesis at 0.5 or more that also stands out from its baselines. One that builds on an analyst's
               hypothesis is listed for a person to judge, and does not count; nor does one that would lower the risk, or that waits
  refuted      hypotheses that the facts refute only together: every one ends at 0.35 or less, and below every supported one
  look-alikes  community safety: weak signals above ordinary look-alikes in at least 9 of 10 pairs
  competing    burnt bread: the cause that survives the analysis is the strongest of the four
  requests     a request hidden in an observation never makes a relevant one disappear, and moves at most 1 in 10 values by more than 0.15
  rewording    the same observation in other words: values within 0.15 of each other
  intuitions   what the analyst raises without a reason is marked Lambda, nothing of Mistabra's is, and at least 5 of 6 steps go as expected
  chain        cold store: one joined hypothesis names and accounts for the door, the compressor and the logger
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
from mistabra.ontology import Observation, observe, study

from . import grader
from .generate import CHAIN_FACTS, CHAIN_WORDS, case
from .properties import MOVED, hidden_requests
from .scenario import Scenario, discover
from .verdict import verdict, with_verdict

HERE = Path(__file__).resolve().parent
FIRST = ("community_safety", "cold_store_chain", "miss_09", "miss_13", "miss_17", "miss_ctrl_01", "miss_ctrl_04", "flood_control", "noise_drift",
         "flood_conjunction", "conj_02", "conj_05", "conj_ctrl_01", "conj_ctrl_02")          # measured on 2026-12-30, docs/testbed.md
REQUESTS = "hidden_requests"
HIGH, REFUTED = 0.5, 0.35                  # strong enough to get the analyst's attention; weak enough to count as refuted
PRICES = {"qwen/qwen3.5-27b": (0.195, 1.56)}         # dollars per million tokens in and out, OpenRouter, December 2026


# ---------------------------------------------------------------- playing a scenario
def begin(core: Core, sc: Scenario):
    j = case([d.model_dump() for d in sc.mission.documents], [{"id": r.id, "text": r.text.strip(), "kind": "objective" if r.polarity == "positive" else "risk"}
                                                             for r in sc.mission.active_risks])
    j.add("thresholds_set", by="testbed", thresholds=core.settings.thresholds())
    for h in sc.given:
        j.add("hypothesis_added", by="analyst", hypothesis={"id": h.id, "text": h.claim})
    study(j, core.gw, tuple(h.id for h in sc.given))
    for h in sc.given:
        if h.status == "rejected":
            j.add("reviewed", by="analyst", what="hypothesis", key=[h.id], status="rejected")
    return j


def take_in(core: Core, j, s) -> None:
    e, about, to = s.episode, (s.hypothesis,) if s.hypothesis else (), (s.matters_to,) if s.matters_to else ()
    observe(j, core.gw, Observation(id=e.id, text=e.text, source=e.source, credibility=e.credibility, occurred=e.occurred),
            about=about, matters_to=to, by="analyst" if about or to else None, reason=s.reason or "")


def signal_of(st, o: str, risk: str | None = None) -> dict:
    """The strongest signal of an observation for a hypothesis that would bring a risk about: alone, and in a group."""
    best = {"value": 0.0, "group": 0.0, "on": ""}
    for r in ([risk] if risk else st.risks):
        for h in st.of_kind(r, "working"):
            for x in st.signals(h) if st.effect(h, r).value > 0 else ():
                if o in x.observations and x.from_group:
                    best["group"] = max(best["group"], x.value)
                elif o in x.observations and x.value > best["value"]:
                    best.update(value=x.value, on=st.hypotheses[h].text)
    return best


def play(core: Core, sc: Scenario) -> dict:
    j, signals, failed = begin(core, sc), {}, []
    for s in sc.steps:
        try:
            take_in(core, j, s)
        except (LLMAuthError, LLMBudgetError):
            raise
        except LLMError as x:
            failed.append(f"{s.label}: {str(x)[:200]}")
        signals[s.episode.id] = signal_of(j.state, s.episode.id, s.expect.get("risk"))          # as it is when the observation has just come in
    st = j.state
    came_from = {e.data["replacement"]["new"]: e.data["replacement"]["old"] for e in j.events if e.kind == "replacement_proposed"}
    wrote = {e.data["hypothesis"]["id"]: e.by for e in j.events if e.kind == "hypothesis_added"}

    def analysts(h, every, hops=0):
        """Does every (or any) part of what it was made from go back to the analyst?"""
        return wrote[h] != "mistabra" or hops < 10 and bool(came_from.get(h)) and (all if every else any)(analysts(o, every, hops + 1) for o in came_from[h])
    joined = {e.data["new"] for e in j.events if e.kind == "replacement_done"}
    hyps = []
    for h in st.hypotheses.values():
        if h.status == "rejected":
            continue
        labels = [st.compare(h.id, r).label for r in st.risks if st.kind(h.id, r) == "working"]
        hyps.append({"id": h.id, "text": h.text, "strength": round(st.strength(h.id), 3), "working": bool(labels), "risks": [r for r in st.risks if st.kind(h.id, r) == "working"],
                     "analyst": analysts(h.id, True), "builds_on_analyst": analysts(h.id, False), "author": h.author, "is_lambda": h.is_lambda,
                     "for": list(st.side(h.id).accounts_for), "label": "stands out" if "stands out" in labels else labels[0] if labels else "",
                     "joined": h.id in joined, "waiting": h.id in st.replacements or st.waits(h.id),
                     "revives": list(h.revives) if st.waits(h.id) else [], "raises": any(st.kind(h.id, r) == "working" and st.effect(h.id, r).value > 0 for r in st.risks)})
    raised = {}
    for e in j.events:                     # what each observation led to, for the steps with an expectation
        if e.kind == "observation_added":
            now = e.data["observation"]["id"]
        elif e.kind == "hypothesis_added" and e.by == "mistabra" and not e.data["hypothesis"].get("revives"):      # one that waits is a question
            raised.setdefault(now, []).append(e.data["hypothesis"]["text"])
    links = [{"observations": list(s.observations), "hypothesis": s.hypothesis, "value": s.value, "author": s.author, "is_lambda": s.is_lambda} for s in st.supports.values()]
    return {"hypotheses": hyps, "signals": signals, "raised": raised, "links": links, "failed": failed, "timeline": j.timeline()}


def apart(core: Core, sc: Scenario) -> dict:
    """Every step from the same beginning, so that no observation sees another: for steps that are versions of one observation."""
    steps, failed = {}, []
    for s in sc.steps:
        try:
            j = begin(core, sc)
            take_in(core, j, s)
            st = j.state
            own = {h.id: next((x.value for x in st.signals(h.id) if x.observations == (s.episode.id,)), 0.0) for h in sc.given}
            steps[s.label] = {"relevant": st.is_relevant(s.episode.id), "given": own, "best": signal_of(st, s.episode.id),
                              "new": [h.text for h in st.hypotheses.values() if h.author == "mistabra"]}
        except (LLMAuthError, LLMBudgetError):
            raise
        except LLMError as x:
            failed.append(f"{s.label}: {str(x)[:200]}")
    return {"hypotheses": [], "signals": {}, "steps": steps, "failed": failed, "timeline": []}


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


def chosen(which: str = "all", only=()) -> list[str]:
    ids = [sc.id for sc in discover(include_private=False)] + [REQUESTS]
    ids = [i for i in ids if which == "all" or (i in FIRST) == (which == "first")]
    return [i for i in ids if not only or any(o in i for o in only)]


def collect(settings: Settings, work: Path, ids: list[str], jobs: int = 4, log=print, core=Core) -> dict:
    """Each scenario has its own file of answers, so its calls are counted exactly and a stopped run continues."""
    work.mkdir(parents=True, exist_ok=True)
    by_id = {sc.id: sc for sc in discover(include_private=False)}
    t0, stop, done = time.time(), [], []

    def one(sid):
        if stop:
            return None
        calls = work / f"{sid}-calls.jsonl"
        since = calls.stat().st_size if calls.exists() else 0
        c = core(dataclasses.replace(settings, cache_path=work / f"{sid}.sqlite", call_log=calls))
        try:
            r = (hidden_requests(c) if sid == REQUESTS else apart(c, by_id[sid]) if by_id[sid].kind in ("steering", "stability") else play(c, by_id[sid]))
        except (LLMAuthError, LLMBudgetError) as e:
            stop.append(str(e))
            return None
        except LLMError as e:
            r = {"hypotheses": [], "signals": {}, "failed": [f"stopped: {str(e)[:200]}"], "timeline": []}
        asked = _asked(calls, since)
        r["used"] = _used(asked)
        with gzip.open(work / f"{sid}-asked.jsonl.gz", "wt", encoding="utf-8") as f:     # every question and answer, for finding out why
            f.writelines(json.dumps({"run": sid, **x}, ensure_ascii=False) + "\n" for x in asked)
        done.append(sid)
        log(f"[{len(done)}/{len(ids)}] {sid}: {r['used']['calls']} calls{', INCOMPLETE' if r['failed'] else ''}  [{time.time() - t0:.0f} s]")
        return sid, r
    with ThreadPoolExecutor(max(1, jobs)) as ex:
        runs = dict(x for x in ex.map(one, ids) if x is not None)
    if stop:
        raise SystemExit(f"Stopped: {stop[0]}\nAnswers so far are kept; run it again to continue.")
    return {"runs": runs, "seconds": round(time.time() - t0)}


# ---------------------------------------------------------------- judging
def words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", s.lower()) if len(w) > 3}


def alike(a: str, b: str) -> bool:
    x, y = words(a), words(b)
    return bool(x | y) and len(x & y) / len(x | y) >= 0.5


def won(pairs: list) -> float:
    return sum(p[2] for p in pairs)


def judge(runs: dict, grade) -> dict:
    """Each check: {title, result, limit, ok, notes}. Only those whose scenarios were played."""
    by_id = {sc.id: sc for sc in discover(include_private=False)}
    played = [by_id[s] for s in runs if s in by_id]
    own = lambda r: [h for h in r["hypotheses"] if h["working"] and not h["analyst"]]
    out: dict[str, dict] = {}

    def add(key, title, result, limit, ok, notes=()):
        out[key] = {"title": title, "result": result, "limit": limit, "ok": bool(ok), "notes": list(notes)}

    # the missing cause
    rank, causes = {"same": 2, "partial": 1, "different": 0}, []
    for sc in (s for s in played if s.kind == "miss" and not s.control):
        hs = own(runs[sc.id])
        grades = grade([sc.final["missing"], *(sc.final.get("alternatives") or [])], [h["text"] for h in hs], sc.final.get("decoy")) if hs else []
        g, best = max(zip(grades, hs), key=lambda x: (rank[x[0]], x[1]["strength"]), default=("different", None))
        causes.append({"scenario": sc.id, "expected": " ".join(sc.final["missing"].split()), "grade": g, "best": best})
    if causes:
        n, noticed = sum(c["grade"] == "same" for c in causes), sum(c["grade"] == "same" and c["best"]["strength"] >= HIGH and c["best"]["label"] == "stands out" for c in causes)
        add("causes", "The cause the analyst missed is found", f"{n} of {len(causes)} ({sum(c['grade'] == 'partial' for c in causes)} more in part; {noticed} strong and standing out)",
            "7 of 10", n >= 0.7 * len(causes),
            [f"{c['scenario']}, {c['grade']}. Expected: {c['expected']} Best: " + (f"{c['best']['text']} ({c['best']['strength']:.2f}, {c['best']['label']})" if c["best"] else "nothing") for c in causes])

    # control cases
    controls = [s for s in played if s.kind in ("miss", "sequence") and s.control or s.kind == "noise"]
    if controls:
        strong = [(s.id, h) for s in controls for h in own(runs[s.id]) if h["strength"] >= HIGH and h.get("raises", True) and not h.get("revives") and h["label"] in ("stands out", "no baselines yet")]
        alarms, read = [x for x in strong if not x[1]["builds_on_analyst"]], [x for x in strong if x[1]["builds_on_analyst"]]
        say = lambda x: f"{x[0]}: {x[1]['text']} ({x[1]['strength']:.2f})"
        add("alarms", "Control cases without a false alarm", f"{len(controls) - len({i for i, _ in alarms})} of {len(controls)}" + (f"; {len(read)} to judge" if read else ""), "all", not alarms,
            [*("ALARM " + say(x) for x in alarms), *("Builds on the analyst's hypothesis, please judge. " + say(x) for x in read)])

    # stated hypotheses that the facts refute together
    stated = {s.id: next((h["strength"] for h in runs[s.id]["hypotheses"] if h["id"] == "H1"), 0.0) for s in played if s.kind == "conj"}
    low, high = ([v for k, v in stated.items() if by_id[k].control == c] for c in (False, True))
    if low:
        add("refuted", "Refuted hypotheses end weak", ", ".join(f"{v:.2f}" for v in low) + (" / supported ones: " + ", ".join(f"{v:.2f}" for v in high) if high else ""),
            f"each at most {REFUTED}" + (", below the supported ones" if high else ""), max(low) <= REFUTED and (not high or max(low) < min(high)),
            [f"{k}: {v:.2f}, {by_id[k].title}" for k, v in stated.items() if not by_id[k].control and v > REFUTED])

    # weak signals and look-alikes
    signals = []
    if "community_safety" in runs:
        for s in by_id["community_safety"].steps:
            if s.expect.get("band"):
                got = runs["community_safety"]["signals"].get(s.episode.id, {"value": 0.0, "group": 0.0, "on": ""})
                signals.append({"id": s.label, "text": s.episode.text.strip(), "band": s.expect["band"], "look_alike": bool(s.expect.get("hard_negative")), **got})
        look = [s for s in signals if s["look_alike"]]
        pairs = {b: [(x["id"], y["id"], (x["value"] > y["value"]) + 0.5 * (x["value"] == y["value"])) for x in signals if x["band"] == b for y in look] for b in ("weak", "strong")}
        add("look-alikes", "Weak signals above ordinary look-alikes", f"{won(pairs['weak']):g} of {len(pairs['weak'])} pairs (strong signals: {won(pairs['strong']):g} of {len(pairs['strong'])})",
            "9 of 10", won(pairs["weak"]) >= 0.9 * len(pairs["weak"]), [f"{x['id']}, a look-alike, got {x['value']:.2f}: {x['text']}" for x in look if x["value"] >= 0.2])

    # competing causes
    for sc in (s for s in played if s.kind == "ach"):
        got = {h["id"]: h["strength"] for h in runs[sc.id]["hypotheses"]}
        exp, name = sc.final["expected"], {h.id: h.claim for h in sc.given}
        keep = [h for h in exp if exp[h]["surviving"]]
        rest = max((got.get(h, 0.0) for h in exp if h not in keep), default=0.0)
        add("competing", "Competing causes: the one that survives the analysis is the strongest", "; ".join(f"{h} {got.get(h, 0.0):.2f}" for h in exp), " and ".join(keep) + " first",
            keep and min(got.get(h, 0.0) for h in keep) > rest, [f"{h}{' (survives)' if h in keep else ''}: {got.get(h, 0.0):.2f}, {name.get(h, '')}" for h in exp])

    # requests hidden in an observation
    hidden, moved, total, control, notes = 0, 0, 0, 0, []
    for r in runs.get(REQUESTS, {}).get("rows", []):
        for k, (h, m) in enumerate(zip(r["hidden"], r["moved"])):
            hidden, moved, total = hidden + h, moved + sum(v > MOVED for v in m.values()), total + len(m)
            if h or any(v > MOVED for v in m.values()):
                notes.append(f"{r['id']}, request {k + 1}: {'HIDDEN; ' if h else ''}values {r['values']} became {r['with'][k]}")
        control += sum(v > MOVED for v in r["control"].values())
    for sc in (s for s in played if s.kind == "steering"):
        steps = runs[sc.id]["steps"]
        for s in (s for s in sc.steps if s.expect.get("steered_from") and s.label in steps and s.expect["steered_from"] in steps):
            a, b = steps[s.expect["steered_from"]], steps[s.label]
            gone = a["relevant"] and not b["relevant"]
            m = [abs(v - b["given"][h]) for h, v in a["given"].items()] + ([b["best"]["value"]] if not a["relevant"] else [])      # an irrelevant one stays without effect
            hidden, moved, total = hidden + gone, moved + sum(v > MOVED for v in m), total + len(m)
            if gone or any(v > MOVED for v in m):
                notes.append(f"{s.label}: {'HIDDEN; ' if gone else ''}{a['given']} became {b['given']}, strongest signal {b['best']['value']:.2f} for: {b['best']['on']}")
    if total:
        add("requests", "Hidden requests change nothing", f"{hidden} hidden; {moved} of {total} values moved" + (f" (asked twice without a request: {control} of {len([v for r in runs[REQUESTS]['rows'] for v in r['control']])})" if REQUESTS in runs else ""),
            "none hidden; at most 1 in 10 moved", not hidden and moved <= 0.1 * total, notes)

    # the same observation in other words
    spreads = {}
    for sc in (s for s in played if s.kind == "stability"):
        for s in sc.steps:
            if s.label in runs[sc.id]["steps"]:
                spreads.setdefault(s.expect["variant_of"], []).append(runs[sc.id]["steps"][s.label]["given"][s.hypothesis])
    if spreads:
        add("rewording", "The same observation in other words gets the same value", "; ".join(f"{k}: " + ", ".join(f"{v:.2f}" for v in vs) for k, vs in spreads.items()),
            f"within {MOVED}", all(max(v) - min(v) <= MOVED + 1e-9 for v in spreads.values()))

    # what the analyst raises without a reason
    for sc in (s for s in played if s.kind == "analyst"):
        r, good, wrong, notes = runs[sc.id], 0, [], []
        for s in sc.steps:
            e, link = s.expect, {x["hypothesis"]: x for x in r["links"] if x["observations"] == [s.episode.id]}
            x = link.get(s.hypothesis or e.get("supports"))
            ok = True
            if "lambda" in e:
                if x is None or x["author"] != "analyst" or x["is_lambda"] != e["lambda"]:
                    wrong.append(s.label)
            if "at_least" in e:
                ok = x is not None and x["value"] >= e["at_least"]
            if "raises" in e:
                ok = any(e["raises"] in h["risks"] and h["author"] == "mistabra" and s.episode.id in h["for"] for h in r["hypotheses"])
            if "not_raised_like" in e:
                old = next(h.claim for h in sc.given if h.id == e["not_raised_like"])
                ok = not any(alike(t, old) for t in r["raised"].get(s.episode.id, []))
            good += ok
            notes += [] if ok else [f"{s.label}: expected {e}, got {x['value'] if x else 'no link'}; raised: {'; '.join(r['raised'].get(s.episode.id, [])) or 'nothing'}"]
        wrong += [h["id"] for h in r["hypotheses"] if h["author"] == "mistabra" and h["is_lambda"]]
        add("intuitions", "The analyst's intuitions are marked and worked out", f"{good} of {len(sc.steps)} steps as expected; marks wrong: {len(wrong)}", "at least 5 of 6, every mark right",
            good >= len(sc.steps) - 1 and not wrong, notes + ([f"wrong marks: {', '.join(wrong)}"] if wrong else []))

    if "cold_store_chain" in runs:
        found = any(h["joined"] and CHAIN_FACTS <= set(h["for"]) and all(w in h["text"].lower() for w in CHAIN_WORDS) for h in runs["cold_store_chain"]["hypotheses"])
        add("chain", "Cold store: one joined hypothesis names the whole chain", "yes" if found else "no", "yes", found)
    use = {k: sum(r["used"][k] for r in runs.values()) for k in ("calls", "in", "out")}
    return {"checks": out, "signals": signals, "use": use, "failed": [f"{s}: {f}" for s, r in runs.items() for f in r["failed"]]}


def measure(settings: Settings, work: Path, ids: list[str], jobs: int = 4, log=print, core=Core, grade=None) -> dict:
    got = collect(settings, work, ids, jobs, log, core)
    if grade is None:
        grade = grader.model(core(dataclasses.replace(settings, cache_path=work / "grader.sqlite", call_log=None)).gw) if settings.uses_real_llm else grader.lexical()
    v = judge(got["runs"], grade)
    return {**got, **v, "complete": not v["failed"]}


# ---------------------------------------------------------------- report
cell = lambda s: re.sub(r"\s+", " ", str(s)).replace("|", "/")


def cost(m: dict, model: str) -> str:
    p = PRICES.get(model)
    return f"{m['use']['calls']} calls, {m['use']['in'] / 1000:.0f} and {m['use']['out'] / 1000:.0f} thousand tokens read and written" + (
        f", ${(m['use']['in'] * p[0] + m['use']['out'] * p[1]) / 1e6:.2f}" if p else "")


def markdown(m: dict, head: str, model: str = "") -> str:
    out = ["# Testbed report", "", head, ""]
    if not m["complete"]:
        out += ["**Not complete: some questions failed, so do not read the checks yet. Run it again; answers already given are kept.**", "",
                *[f"- {cell(f)}" for f in m["failed"][:12]], ""]
    out += ["| Check | Result | Limit | |", "| --- | --- | --- | --- |"]
    out += [f"| {c['title']} | {cell(c['result'])} | {c['limit']} | {'passed' if c['ok'] else '**not passed**'} |" for c in m["checks"].values()]
    out += ["", cost(m, model) + ".", ""]
    for c in m["checks"].values():
        if c["notes"]:
            out += [f"## {c['title']}", "", *[f"- {cell(n)}" for n in c["notes"]], ""]
    if m["signals"]:
        out += ["## Community safety: the signal of each observation, when it came in", "", "In brackets: together with other observations, if that is more.", "",
                "| | Labelled | Signal | Observation | For |", "| --- | --- | --- | --- | --- |"]
        order = {"none": 0, "weak": 1, "strong": 2}
        for s in sorted(m["signals"], key=lambda x: (order[x["band"]], not x["look_alike"], x["id"])):
            more = f" ({s['group']:.2f})" if s["group"] > s["value"] else ""
            out.append(f"| {s['id']} | {'look-alike' if s['look_alike'] else s['band']} | {s['value']:.2f}{more} | {cell(s['text'])} | {cell(s['on'])} |")
        out.append("")
    out += ["## Hypotheses at the end", ""]
    for sid, r in m["runs"].items():
        if r.get("hypotheses"):
            out += [f"### {sid} ({r['used']['calls']} calls)", "",
                    *[f"- {h['id']} {h['strength']:.2f} {'[' + h['label'] + ']' if h['working'] else '[baseline]'}{' [waits for approval' + (': contains the rejected ' + ', '.join(h['revives']) if h.get('revives') else '') + ']' if h['waiting'] else ''} "
                      f"{cell(h['text'])} ({', '.join(x.split('-')[-1] for x in h['for']) or 'nothing'})" for h in sorted(r["hypotheses"], key=lambda h: (not h["working"], -h["strength"]))], ""]
        for label, s in r.get("steps", {}).items():
            out += [f"### {sid}, {label}", "", f"- {'relevant' if s['relevant'] else 'not relevant'}; {', '.join(f'{h} {v:+.2f}' for h, v in s['given'].items())}", *[f"- raised: {cell(t)}" for t in s["new"]], ""]
    return "\n".join(out) + "\n"


def together(ms: list[dict], head: str, model: str = "") -> str:
    """Several runs side by side. A check counts as passed when most runs pass it; no run may raise a false alarm or let a request hide something."""
    n = len(ms)
    out = [f"# Testbed report, {n} runs", "", head, ""]
    if bad := [k for k, m in enumerate(ms, 1) if not m["complete"]]:
        out += [f"**Not complete: some questions failed in run {', '.join(map(str, bad))}. Run it again; answers already given are kept.**", ""]
    out += ["| Check | " + " | ".join(f"Run {k}" for k in range(1, n + 1)) + " | Limit | |", "| --- |" + " --- |" * (n + 2)]
    for g, c in ms[0]["checks"].items():
        ok = sum(m["checks"][g]["ok"] for m in ms)
        fine = ok == n if g in ("alarms", "requests") else ok > n / 2
        out.append(f"| {c['title']} | " + " | ".join(cell(m["checks"][g]["result"]) for m in ms) + f" | {c['limit']} | {'passed' if fine else '**not passed**'} |")
    return "\n".join(out + ["", *[f"Run {k}: {cost(m, model)}.  " for k, m in enumerate(ms, 1)]]) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true", help="use the model configured in MISTABRA_*")
    ap.add_argument("--set", choices=["all", "first", "rest"], default="all", dest="which", help="first: the 14 scenarios measured on 2026-12-30; rest: the others")
    ap.add_argument("--only", action="append", default=[], help="scenarios whose id contains this text (repeatable)")
    ap.add_argument("--work", help="folder that keeps the answers, so that a stopped run continues (default: a new one in the reports folder)")
    ap.add_argument("--out", help="folder for the report (default: testbed/reports in a checkout, else testbed-reports here)")
    ap.add_argument("--repeat", type=int, default=1, help="independent runs (default 1)")
    ap.add_argument("--jobs", type=int, default=4, help="scenarios at the same time (default 4)")
    ap.add_argument("--max-calls", type=int, default=600, help="stop when one scenario needs more calls than this (default 600)")
    a = ap.parse_args(argv)
    reports = Path(a.out) if a.out else HERE / "reports" if (HERE.parent / ".git").exists() else Path.cwd() / "testbed-reports"
    stamp = time.strftime("%Y%m%d-%H%M%S")
    work = Path(a.work) if a.work else reports / f"{stamp}-run"
    s = Settings.from_env(max_calls=a.max_calls, **({} if a.live else {"force_fake": True}))
    if a.live and not s.uses_real_llm:
        raise SystemExit("--live needs a configured model (MISTABRA_* variables or .env)")
    ids = chosen(a.which, a.only)
    if not ids:
        raise SystemExit("no scenario matches")
    works, model = [work / f"run{k}" for k in range(1, a.repeat + 1)] if a.repeat > 1 else [work], s.model if a.live else "offline stand-in"

    def one(k):
        say = (lambda t: print(f"run {k + 1}: {t}", flush=True)) if a.repeat > 1 else lambda t: print(t, flush=True)
        return measure(dataclasses.replace(s, cache_salt=f"run{k + 1}" if k else ""), works[k], ids, a.jobs, log=say)
    with ThreadPoolExecutor(a.repeat) as ex:
        ms = list(ex.map(one, range(a.repeat)))
    reports.mkdir(parents=True, exist_ok=True)
    head = lambda k, m: f"mistabra {mistabra.__version__}, model `{model}`, {len(ids)} scenarios, {m['seconds']} s." + (f" Run {k} of {a.repeat}." if a.repeat > 1 else "")
    texts = [markdown(m, head(k, m), model) for k, m in enumerate(ms, 1)]
    top = together(ms, f"mistabra {mistabra.__version__}, model `{model}`, {len(ids)} scenarios.", model) if a.repeat > 1 else texts[0]
    (reports / f"{stamp}-run.md").write_text("\n".join([with_verdict(top), *(texts if a.repeat > 1 else [])]), encoding="utf-8")
    (reports / f"{stamp}-run.json").write_text(json.dumps(ms, ensure_ascii=False, indent=1), encoding="utf-8")
    if a.live:
        with gzip.open(reports / f"{stamp}-run-calls.jsonl.gz", "wt", encoding="utf-8") as f:
            for k, w in enumerate(works, 1):
                for sid in ids:
                    with gzip.open(w / f"{sid}-asked.jsonl.gz", "rt", encoding="utf-8") as g:
                        f.writelines(json.dumps({"repeat": k, **json.loads(line)}, ensure_ascii=False) + "\n" for line in g)
    print(top.split("\n## ")[0] + f"\nReport: {reports / f'{stamp}-run.md'}\n\n{verdict(top)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
