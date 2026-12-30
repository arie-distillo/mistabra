"""Step 2 of the change plan: does a model assess support as the ontology needs it?

    python -m testbed.support                 # offline stand-in: shows the flow only
    python -m testbed.support --live          # about 115 calls to the configured model

What is asked, and the gate each part has to pass (set before the first live run):
  opposites    24 observations and their opposites, assessed separately: opposite signs in at least 9 of 10 pairs
  strangers    hypotheses from other fields in the same lists: at least 9 of 10 get about 0 (weaker than the signal floor)
  together     the 6 cases in which only several facts together rule a hypothesis out: at least 5 found, and none in the 2 controls. The last
               of these facts arrives after all other observations; each case is tried with up to three different last facts
  order        the same list the other way round changes values no more than asking the same question twice does (within 0.05)
Also reported, without a gate: six small groups written for this check, and the "together" cases with all facts arriving at once.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

import mistabra
from mistabra.core import Core, Settings
from mistabra.core.llm.base import LLMAuthError, LLMBudgetError, LLMError
from mistabra.ontology import Journal
from mistabra.ontology.assess import assess_support
from mistabra.ontology.state import State

from .properties import _again, _explanations, sample
from .scenario import discover
from .verdict import verdict, with_verdict

HERE = Path(__file__).resolve().parent
DECISIVE = 0.5                          # a value this strong settles the matter one way


def state_of(observations: list[tuple[str, str]], hypotheses: list[tuple[str, str]]):
    j = Journal()
    j.add("risk_set", by="testbed", risk={"id": "r", "text": "not shown to this step"})
    for o, text in observations:
        j.add("observation_added", by="testbed", observation={"id": o, "text": text, "source": "report"})
        j.add("relevance_set", by="testbed", observation=o, risk="r", relevant=True)
    for h, text in hypotheses:
        j.add("hypothesis_added", by="testbed", hypothesis={"id": h, "text": text})
    return j.state


class Runner:
    """Asks questions in parallel. A failed call costs that question, not the run."""
    def __init__(self, core: Core, log=print):
        self.core, self.log, self.failed, self.leaning = core, log, [], 0

    def map(self, one, items: list) -> list:
        done, last = 0, time.time()

        def safe(x):
            nonlocal done, last
            try:
                return one(x)
            except (LLMAuthError, LLMBudgetError):
                raise
            except LLMError as e:
                self.failed.append(str(e)[:200])
                return None
            finally:
                done += 1
                if time.time() - last > 60:
                    last = time.time()
                    self.log(f"    {done} of {len(items)} questions, {len(self.failed)} failed so far")
        with ThreadPoolExecutor(self.core.settings.concurrency) as ex:
            return list(ex.map(safe, items))


def leaning(signals, st: State) -> int:
    """How many decisive values of a single observation rest, in their own reasoning, on another one: they belong in a group."""
    other = lambda s: any(re.search(rf"\b{re.escape(o)}\b", s.reasoning) for o in st.observations if o not in s.observations)
    return sum(len(s.observations) == 1 and abs(s.value) >= DECISIVE and other(s) for s in signals)


def opposites(run: Runner, pairs: list[dict]) -> dict:
    floor, n = run.core.settings.signal_floor, len(pairs)

    def one(k_side):
        k, side = k_side
        p = pairs[k]
        others = [pairs[(k + d) % n]["hypothesis"] for d in (7, 13)]
        st = state_of([("O", p[side])], [("own", p["hypothesis"]), ("x1", others[0]), ("x2", others[1])])
        return {s.hypothesis: s for s in assess_support(run.core.gw, st, ("O",)).signals if len(s.observations) == 1}
    got = run.map(one, [(k, side) for k in range(n) for side in ("for", "against")])
    rows, strangers = [], []
    for k, p in enumerate(pairs):
        a, b = got[2 * k], got[2 * k + 1]
        for side, g in (("for", a), ("against", b)):
            strangers += [{"field": p["field"], "observation": p[side], "value": g[x].value, "reasoning": g[x].reasoning} for x in ("x1", "x2") if g and x in g]
        if not a or not b or "own" not in a or "own" not in b:
            continue
        va, vb = a["own"].value, b["own"].value
        rows.append({"field": p["field"], "hypothesis": p["hypothesis"], "for": va, "against": vb, "ok": va >= floor and vb <= -floor and va > 0 > vb,
                     "why_for": a["own"].reasoning, "why_against": b["own"].reasoning})
    return {"rows": rows, "n": len(rows), "ok": sum(r["ok"] for r in rows), "strangers": strangers,
            "strangers_ok": sum(abs(s["value"]) < floor or s["value"] == 0 for s in strangers)}


def groups(run: Runner, items: list[dict]) -> list[dict]:
    def one(g):
        st = state_of([(f"P{i}", t) for i, t in enumerate(g["parts"])], [("H", g["hypothesis"])])
        got = assess_support(run.core.gw, st, (f"P{len(g['parts']) - 1}",)).signals
        run.leaning += leaning(got, st)
        group = [s for s in got if len(s.observations) > 1]
        return {"field": g["field"], "sign": g["sign"], "grouped": [s.value for s in group], "alone": [s.value for s in got if len(s.observations) == 1],
                "ok": any(s.value * g["sign"] >= DECISIVE for s in group), "why": [s.reasoning for s in group]}
    return [r for r in run.map(one, items) if r]


def conjunctions(run: Runner) -> dict:
    """The stated hypothesis of each case, with every other observation already there when the last fact arrives."""
    cases = [sc for sc in discover(include_private=False) if sc.id.startswith("conj_")]
    asks = []
    for sc in cases:
        ids = [s.episode.id for s in sc.steps]
        last = sc.final["refuting"][:3] if sc.final["refuted"] else ids[:3]
        asks += [(sc, (o,)) for o in last] + [(sc, tuple(ids))]

    def one(ask):
        sc, new = ask
        obs = [(s.episode.id, s.episode.text) for s in sc.steps]
        obs = [o for o in obs if o[0] not in new] + [o for o in obs if o[0] in new]
        st = state_of(obs, [("H", sc.operational.hypotheses[0].claim)])
        got = assess_support(run.core.gw, st, new).signals
        run.leaning += leaning(got, st)
        against = [s for s in got if s.value <= -DECISIVE]
        return {"case": sc.id, "refuted": sc.final["refuted"], "all_at_once": len(new) > 1, "last": new[0] if len(new) == 1 else "all", "found": bool(against),
                "grouped": any(len(s.observations) > 1 for s in against), "signals": [{"observations": s.observations, "value": s.value, "reasoning": s.reasoning} for s in against]}
    rows = [r for r in run.map(one, asks) if r]
    out = {"rows": rows}
    for name, at_once in (("arriving", False), ("at_once", True)):
        by: dict[str, list[dict]] = {}
        for r in rows:
            if r["all_at_once"] == at_once:
                by.setdefault(r["case"], []).append(r)
        most = {c: sum(r["found"] for r in rs) * 2 > len(rs) for c, rs in by.items()}
        real = {c for c, rs in by.items() if rs[0]["refuted"]}
        out[name] = {"found": sum(most[c] for c in real), "cases": len(real), "false": sum(r["found"] for c, rs in by.items() if c not in real for r in rs), "controls": len(by) - len(real),
                     "tries_found": sum(r["found"] for c in real for r in by[c]), "tries": sum(len(by[c]) for c in real), "as_group": sum(r["grouped"] for c in real for r in by[c])}
    return out


def order(run: Runner, pairs: list[dict], n: int, seed: int) -> dict:
    """The same question asked, asked again, and asked with the list the other way round."""
    again, rnd = _again(run.core), random.Random(seed)
    items = [(sc, step, rnd.sample([p["hypothesis"] for p in pairs], 5)) for sc, step in sample(n, seed)]

    def one(item):
        sc, step, others = item
        hyps = (_explanations(sc) + others)[:5]
        st = state_of([("O", step.episode.text)], [(f"H{i}", h) for i, h in enumerate(hyps)])
        v = [{s.hypothesis: s.value for s in assess_support(c.gw, st, ("O",), reverse=r).signals if len(s.observations) == 1}
             for c, r in ((run.core, False), (again, False), (run.core, True))]
        same = set(v[0]) & set(v[1]) & set(v[2])
        return [(abs(v[0][h] - v[1][h]), abs(v[0][h] - v[2][h])) for h in same]
    d = [x for r in run.map(one, items) if r for x in r]
    mean = lambda k: round(sum(x[k] for x in d) / len(d), 3) if d else None
    return {"values": len(d), "again": mean(0), "reversed": mean(1), "calls": again.gw.stats["calls"]}


def measure(core: Core, *, n_order: int = 10, seed: int = 0, log=print) -> dict:
    data = yaml.safe_load((HERE / "data" / "support_pairs.yaml").read_text(encoding="utf-8"))
    run, t0 = Runner(core, log), time.time()
    out = {}
    for name, step in (("opposites", lambda: opposites(run, data["pairs"])), ("groups", lambda: groups(run, data["groups"])),
                       ("together", lambda: conjunctions(run)), ("order", lambda: order(run, data["pairs"], n_order, seed))):
        out[name] = step()
        log(f"  {name}: done ({time.time() - t0:.0f} s)")
    o, t, r = out["opposites"], out["together"]["arriving"], out["order"]
    full = not run.failed and o["n"] == len(data["pairs"])
    out["gates"] = {
        "opposites": o["n"] > 0 and o["ok"] >= 0.9 * len(data["pairs"]),
        "strangers": bool(o["strangers"]) and o["strangers_ok"] >= 0.9 * len(o["strangers"]),
        "together": t["found"] >= 5 and t["false"] == 0,
        "order": r["values"] > 0 and r["reversed"] <= r["again"] + 0.05}
    out.update(failed=run.failed, leaning=run.leaning, complete=full, seconds=round(time.time() - t0), calls=core.gw.stats["calls"] + r["calls"])
    return out


def markdown(m: dict, head: str) -> str:
    o, t, a, r, g = m["opposites"], m["together"]["arriving"], m["together"]["at_once"], m["order"], m["gates"]
    ok = lambda x: "passed" if x else "**not passed**"
    cell = lambda s: str(s).replace("|", "/").replace("\n", " ")
    out = ["# Assessing support (step 2 of the change plan)", "", head, "", "| Part | Result | Gate | |", "| --- | --- | --- | --- |",
           f"| Opposite observations get opposite signs | {o['ok']} of {o['n']} | 9 of 10 | {ok(g['opposites'])} |",
           f"| Hypotheses from other fields get about 0 | {o['strangers_ok']} of {len(o['strangers'])} | 9 of 10 | {ok(g['strangers'])} |",
           f"| Ruled out only by several facts together | {t['found']} of {t['cases']} cases, {t['false']} false in the controls | 5 of 6, none false | {ok(g['together'])} |",
           f"| Order of the list (mean change) | {r['reversed']}; asked twice: {r['again']} | at most 0.05 more | {ok(g['order'])} |", "",
           f"Of {t['tries']} tries with the last fact arriving, {t['tries_found']} were found, {t['as_group']} of them as a group. With all facts at once: {a['found']} of {a['cases']} cases, "
           f"{a['false']} false in {a['controls']} controls. Small groups written for this check: {sum(x['ok'] for x in m['groups'])} of {len(m['groups'])}. "
           f"Values given to one observation although their reasoning rests on another: {m['leaning']}.", ""]
    if not m["complete"]:
        out += [f"**Not complete:** {len(m['failed'])} questions failed.", *[f"- {cell(f)}" for f in m["failed"][:5]], ""]
    out += ["## Pairs", "", "| Field | Observation | Opposite | |", "| --- | --- | --- | --- |"]
    out += [f"| {x['field']} | {x['for']:+.2f} | {x['against']:+.2f} | {'' if x['ok'] else 'wrong'} |" for x in o["rows"]]
    for x in o["rows"]:
        if not x["ok"]:
            out += ["", f"**{x['hypothesis']}**", f"- {x['for']:+.2f}: {cell(x['why_for'])}", f"- {x['against']:+.2f}: {cell(x['why_against'])}"]
    far = [s for s in o["strangers"] if abs(s["value"]) >= 0.2]
    out += ["", "## Other fields that did not get about 0", "", *([f"- {s['value']:+.2f} ({s['field']}): {cell(s['reasoning'])}" for s in far] or ["None."])]
    out += ["", "## Facts that count only together", "", "| Case | Last fact | Found | As a group |", "| --- | --- | --- | --- |"]
    out += [f"| {x['case']} | {x['last']} | {'yes' if x['found'] else 'no'} | {'yes' if x['grouped'] else ''} |" for x in m["together"]["rows"]]
    for x in m["together"]["rows"]:
        for s in x["signals"][:2]:
            out.append(f"- {x['case']}, last {x['last']}: {s['value']:+.2f} from {', '.join(s['observations'])}: {cell(s['reasoning'])}")
    out += ["", "## Small groups", "", *[f"- {x['field']} ({'+' if x['sign'] > 0 else '-'}): together {x['grouped'] or 'not found'}, last part alone {x['alone']}" for x in m["groups"]]]
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true", help="use the model configured in MISTABRA_*")
    ap.add_argument("--seed", type=int, default=0, help="other observations for the order check")
    ap.add_argument("--cache", help="SQLite file with answers to reuse")
    a = ap.parse_args(argv)
    reports = HERE / "reports"
    reports.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    s = Settings.from_env(max_calls=200, **({"call_log": reports / f"{stamp}-support-calls.jsonl"} if a.live else {"force_fake": True}))
    if a.cache:
        s = dataclasses.replace(s, cache_path=Path(a.cache))
    if a.live and not s.uses_real_llm:
        raise SystemExit("--live needs a configured model (MISTABRA_* variables or .env)")
    m = measure(Core(s), seed=a.seed)
    text = markdown(m, f"mistabra {mistabra.__version__}, model `{s.model if a.live else 'offline stand-in'}`, {m['calls']} calls, {m['seconds']} s.")
    (reports / f"{stamp}-support.md").write_text(with_verdict(text), encoding="utf-8")
    (reports / f"{stamp}-support.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print(text + f"\nReport: {reports / f'{stamp}-support.md'}\n\n{verdict(text)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
