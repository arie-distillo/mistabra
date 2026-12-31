"""Does Mistabra write useful hypotheses, and link them to the risk rightly? (step 3 of the change plan)

    python -m testbed.generate                       # offline stand-in: shows the flow only
    python -m testbed.generate --live                # with the model configured in MISTABRA_*
    python -m testbed.generate --live --only cold    # only some scenarios

Refining, joining and looking again are part of the flow: for the cold store, one joined hypothesis at the end should account for, and
name, the door, the compressor and the logger (gate of step 4). Four scenarios are played, observation by observation, as in a real case. The report lists what was written, for a person to read:
  baselines    does each name ONE specific everyday cause? Not a denial, a restatement or a catch-all. An everyday cause may well affect the
               risk; then it becomes a working hypothesis, and the reasoning for that should make sense. A person judges both
Counted:
  selection    of the facts that lead to the cause in the "miss" scenarios, at least 9 of 10 are kept (gate), without any hypothesis to go by.
               The same for the labelled weak and strong signals of the community-safety scenario (gate). How many of the other facts are dropped is shown: each one kept costs calls, but loses nothing
  links        the known causes of the "miss" scenarios lead to their risk; causes from unrelated fields do not (gate: 9 of 10 each)
  context      hypotheses that cannot hold with the context get a warning, others do not (gate: at most one mistake)
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

import mistabra
from mistabra.core import Core, Settings
from mistabra.core.llm.base import LLMAuthError, LLMBudgetError, LLMError
from mistabra.ontology import Journal, Observation
from mistabra.ontology.link import check_context, link_to_risk
from mistabra.ontology.observe import observe, select

from .scenario import discover
from .verdict import verdict, with_verdict

HERE = Path(__file__).resolve().parent
DEFAULT = ("cold_store_chain", "miss_05", "flood_conjunction", "noise_drift")
CHAIN_FACTS = {f"cold_store_chain-e{n}" for n in (3, 4, 6, 7)}         # the logger gap, the door, the compressor before the second gap, the alarm
CHAIN_WORDS = ("door", "compressor", "logger")
VAGUE = re.compile(r"\b(normal operations?|routine (activity|operations?)|usual (activity|business)|human error|some reason|or|unrelated|harmless|safe limits|normally|without consequences)\b", re.I)


def case(docs, risks) -> Journal:
    j = Journal()
    j.add("context_set", by="testbed", context={"version": "1", "documents": docs})
    for r in risks:
        j.add("risk_set", by="testbed", risk=r)
    return j


def play(core: Core, sc, log=print) -> dict:
    """One scenario as a stream of observations, starting without any hypothesis."""
    j = case([d.model_dump() for d in sc.mission.documents], [{"id": r.id, "text": r.text.strip(), "kind": "objective" if r.polarity == "positive" else "risk"}
                                                             for r in sc.mission.active_risks])
    failed, t0 = [], time.time()
    for k, step in enumerate(sc.steps, 1):
        e = step.episode
        try:
            observe(j, core.gw, Observation(id=e.id, text=e.text, source=e.source, credibility=e.credibility, occurred=e.occurred))
        except (LLMAuthError, LLMBudgetError):
            raise
        except LLMError as x:
            failed.append(f"{e.id}: {str(x)[:200]}")
        log(f"    {sc.id}: {k} of {len(sc.steps)} observations, {len(j.state.hypotheses)} hypotheses ({time.time() - t0:.0f} s)")
    st = j.state
    texts = {e.data["hypothesis"]["id"]: e.data["hypothesis"]["text"] for e in j.events if e.kind == "hypothesis_added"}
    moves, back = [], []
    for e in j.events:
        if e.kind == "replacement_proposed":
            r = e.data["replacement"]
            moves.append({"new": r["new"], "text": texts[r["new"]], "old": {o: texts[o] for o in r["old"]}, "why": r["reasoning"], "result": "waiting", "because": "", "gone": []})
        elif e.kind in ("replacement_done", "replacement_withdrawn"):
            m = next(x for x in reversed(moves) if x["new"] == e.data["new"])
            before, after = j.at(e.seq - 1), j.at(e.seq)
            m.update(result=e.kind.split("_")[1], because=e.why, gone=[o for o in m["old"] if o in before.hypotheses and o not in after.hypotheses],
                     covers={o: before.side(o).accounts_for for o in m["old"] if o in before.hypotheses}, own=before.side(m["new"]).accounts_for)
        elif e.kind == "relevance_set" and e.why.startswith("looked at again"):
            back.append({"observation": e.data["observation"], "why": e.why})
    why = {e.data["hypothesis"]["id"]: e.why for e in j.events if e.kind == "hypothesis_added"}
    hyps = []
    for h in st.hypotheses.values():
        side = st.side(h.id)
        hyps.append({"id": h.id, "text": h.text, "blind": why[h.id].startswith("an everyday explanation"), "independent": h.independent, "why": why[h.id],
                     "leads": {r: ({"value": x.value, "reasoning": x.reasoning} if (x := st.effect(h.id, r)) else None) for r in st.risks},
                     "kind": {r: st.kind(h.id, r) for r in st.risks}, "strength": round(side.strength, 2), "for": side.accounts_for, "against": side.weakened_by,
                     "label": {r: st.compare(h.id, r).label for r in st.risks if st.kind(h.id, r) == "working"},
                     "warnings": [{"context": c.context, "reasoning": c.reasoning} for c in st.conflicts.values() if c.hypothesis == h.id]})
    return {"id": sc.id, "risks": {r.id: r.text for r in st.risks.values()}, "missing": (sc.final.get("missing") or "").strip(), "failed": failed,
            "observations": [{"id": o.id, "text": o.text, "relevant": [r for r in st.risks if st.relevance.get((o.id, r))],
                              "why": [e.why for e in j.events if e.kind == "relevance_set" and e.data["observation"] == o.id]} for o in st.observations.values()],
            "hypotheses": hyps, "moves": moves, "back": back, "timeline": j.timeline()}


def _each(core: Core, one, items: list, failed: list) -> list:
    def safe(x):
        try:
            return one(x)
        except (LLMAuthError, LLMBudgetError):
            raise
        except LLMError as e:
            failed.append(str(e)[:200])
    with ThreadPoolExecutor(core.settings.concurrency) as ex:
        return [r for r in ex.map(safe, items) if r is not None]


def selection(core: Core, failed: list) -> dict:
    """Each fact of the "miss" scenarios by itself, before there is any hypothesis: the hardest moment to see that it matters."""
    steps = [(sc, s) for sc in discover(include_private=False) if sc.final.get("missing") for s in sc.steps if s.expect.get("role")]
    ours = [x for x in steps if x[1].expect["role"] == "cluster_member"]
    rest: dict[str, list] = {}
    for sc, s in steps:
        if s.expect["role"] == "distractor":
            rest.setdefault(sc.id, []).append((sc, s))
    items = ours + [x for r in rest.values() for x in r[::3]]       # a third of the others is enough to see the share

    def one(x):
        sc, s = x
        j = case([d.model_dump() for d in sc.mission.documents], [{"id": "r", "text": sc.mission.active_risks[0].text.strip()}])
        j.add("observation_added", by="testbed", observation=Observation(id="O", text=s.episode.text, source=s.episode.source))
        kept, why = select(core.gw, j.state, "O", "r")
        return {"id": s.episode.id, "text": s.episode.text, "risk": sc.mission.active_risks[0].text.strip(), "matters": s.expect["role"] == "cluster_member", "kept": kept, "why": why}
    rows = _each(core, one, items, failed)
    town = next(sc for sc in discover(include_private=False) if sc.id == "community_safety")
    risk = next(r for r in town.mission.active_risks if r.id == "attack")

    def signal(s):
        j = case([d.model_dump() for d in town.mission.documents], [{"id": "r", "text": risk.text.strip()}])
        j.add("observation_added", by="testbed", observation=Observation(id="O", text=s.episode.text, source=s.episode.source))
        kept, why = select(core.gw, j.state, "O", "r")
        return {"id": s.episode.id, "text": s.episode.text, "risk": risk.text.strip(), "band": s.expect["band"], "kept": kept, "why": why}
    signals = _each(core, signal, [s for s in town.steps if s.expect.get("risk") == "attack" and s.expect.get("band")], failed)
    strong, ordinary = [r for r in signals if r["band"] != "none"], [r for r in signals if r["band"] == "none"]
    a, b = [r for r in rows if r["matters"]], [r for r in rows if not r["matters"]]
    return {"rows": rows, "matter": len(a), "kept": sum(r["kept"] for r in a), "other": len(b), "dropped": sum(not r["kept"] for r in b),
            "signals": signals, "strong": len(strong), "strong_kept": sum(r["kept"] for r in strong), "ordinary": len(ordinary),
            "ordinary_dropped": sum(not r["kept"] for r in ordinary)}


def links(core: Core, failed: list) -> dict:
    """The known cause of each "miss" scenario beside four causes from unrelated fields, against the risk of that scenario."""
    strange = [p["hypothesis"] for p in yaml.safe_load((HERE / "data" / "support_pairs.yaml").read_text(encoding="utf-8"))["pairs"]]
    cases = [sc for sc in discover(include_private=False) if sc.final.get("missing")]

    def one(k):
        sc, r = cases[k], cases[k].mission.active_risks[0]
        j = case([d.model_dump() for d in sc.mission.documents], [{"id": "r", "text": r.text.strip()}])
        texts = [sc.final["missing"].strip(), *(strange[(4 * k + d) % len(strange)] for d in range(4))]
        for n, t in enumerate(texts):
            j.add("hypothesis_added", by="testbed", hypothesis={"id": f"H{n}", "text": t})
        got = {x.hypothesis: x for x in link_to_risk(core.gw, j.state, tuple(j.state.hypotheses))}
        return [{"case": sc.id, "risk": r.text.strip(), "text": t, "known": n == 0, "value": got[f"H{n}"].value if f"H{n}" in got else None,
                 "reasoning": got[f"H{n}"].reasoning if f"H{n}" in got else "left out"} for n, t in enumerate(texts)]
    rows = [x for r in _each(core, one, list(range(len(cases))), failed) for x in r]
    band = core.settings.baseline_band
    known, other = [r for r in rows if r["known"]], [r for r in rows if not r["known"]]
    for r in rows:
        r["ok"] = r["value"] is not None and (r["value"] >= band if r["known"] else abs(r["value"]) < band)
    return {"rows": rows, "known": len(known), "known_ok": sum(r["ok"] for r in known), "other": len(other), "other_ok": sum(r["ok"] for r in other)}


def context(core: Core, failed: list) -> dict:
    def one(x):
        j, texts = case([{"id": "d", "title": "", "text": x["document"]}], [{"id": "r", "text": "not shown to this step"}]), [x["conflict"], *x["fine"]]
        for n, t in enumerate(texts):
            j.add("hypothesis_added", by="testbed", hypothesis={"id": f"H{n}", "text": t})
        got = {w.hypothesis: w for w in check_context(core.gw, j.state, tuple(j.state.hypotheses))}
        return [{"text": t, "conflict": n == 0, "warned": f"H{n}" in got, "quote": got[f"H{n}"].context if f"H{n}" in got else "",
                 "reasoning": got[f"H{n}"].reasoning if f"H{n}" in got else ""} for n, t in enumerate(texts)]
    items = yaml.safe_load((HERE / "data" / "context_pairs.yaml").read_text(encoding="utf-8"))
    rows = [x for r in _each(core, one, items, failed) for x in r]
    return {"rows": rows, "n": len(rows), "wrong": sum(r["conflict"] != r["warned"] for r in rows), "complete": len(rows) == sum(1 + len(x["fine"]) for x in items)}


def measure(core: Core, only=(), log=print) -> dict:
    t0, failed = time.time(), []
    scenarios = [s for s in discover(include_private=False) if any(o in s.id for o in (only or DEFAULT))]
    if not scenarios:
        raise SystemExit(f"no scenario id contains {' or '.join(only)!r}")
    s, l, c = selection(core, failed), links(core, failed), context(core, failed)
    log(f"  selection, links and context: done ({time.time() - t0:.0f} s)")
    cases = [play(core, sc, log) for sc in scenarios]
    failed += [f for x in cases for f in x["failed"]]
    pairs = [(h, r) for x in cases for h in x["hypotheses"] if h["blind"] for r in x["risks"]]
    blind = {"written": sum(h["blind"] for x in cases for h in x["hypotheses"]), "n": len(pairs), "ok": sum(h["kind"][r] == "baseline" for h, r in pairs)}
    cold = next((x for x in cases if x["id"] == "cold_store_chain"), None)
    joined = {v["new"] for x in cases for v in x["moves"] if v["result"] == "done"}
    share = lambda ok, n: n > 0 and ok >= 0.9 * n
    return {"cases": cases, "selection": s, "links": l, "context": c, "blind": blind, "failed": failed, "seconds": round(time.time() - t0), "calls": core.gw.stats["calls"],
            "gates": {"selection": share(s["kept"], s["matter"]), "signals": share(s["strong_kept"], s["strong"]), "known": share(l["known_ok"], l["known"]), "unrelated": share(l["other_ok"], l["other"]),
                      "context": c["complete"] and c["wrong"] <= 1,
                      **({"chain": any(h["id"] in joined and CHAIN_FACTS <= set(h["for"]) and all(w in h["text"].lower() for w in CHAIN_WORDS)
                                            for h in cold["hypotheses"])} if cold else {})}}


def markdown(m: dict, head: str) -> str:
    ok, cell = (lambda x: "passed" if x else "**not passed**"), (lambda s: str(s).replace("|", "/").replace("\n", " "))
    s, b, l, c, g = m["selection"], m["blind"], m["links"], m["context"], m["gates"]
    out = ["# Generating and linking hypotheses (step 3 of the change plan)", "", head, "", "| Part | Result | Gate | |", "| --- | --- | --- | --- |",
           f"| Facts that lead to the cause are kept as relevant | {s['kept']} of {s['matter']} (other facts dropped: {s['dropped']} of {s['other']}) | 9 of 10 | {ok(g['selection'])} |",
           f"| Weak and strong signals (community safety) are kept | {s['strong_kept']} of {s['strong']} (ordinary look-alikes dropped: {s['ordinary_dropped']} of {s['ordinary']}) | 9 of 10 | {ok(g['signals'])} |",
           f"| Known causes lead to their risk | {l['known_ok']} of {l['known']} | 9 of 10 | {ok(g['known'])} |",
           f"| Causes from unrelated fields do not | {l['other_ok']} of {l['other']} | 9 of 10 | {ok(g['unrelated'])} |",
           f"| Warnings about the context | {c['wrong']} wrong of {c['n']} | at most 1 | {ok(g['context'])} |",
           *([f"| Cold store: a joined hypothesis accounts for door, compressor and logger | {'yes' if g['chain'] else 'no'} | yes | {ok(g['chain'])} |"] if "chain" in g else []),
           f"| Hypotheses from the baseline step are everyday causes, rightly linked | {b['written']} to read below; {b['n'] - b['ok']} affect a risk | 9 of 10 | **for you to judge** |", ""]
    if m["failed"]:
        out += [f"**Not complete:** {len(m['failed'])} questions failed.", *[f"- {cell(f)}" for f in m["failed"][:8]], ""]
    for x in m["cases"]:
        hs = x["hypotheses"]
        out += [f"## {x['id']}", "", *[f"Risk {r}: {cell(t)}" + "  " for r, t in x["risks"].items()], ""]
        if x["missing"]:
            out += [f"The cause this scenario is about: {cell(x['missing'])}", ""]
        out += ["| Observation | | Relevant |", "| --- | --- | --- |", *[f"| {o['id'].split('-')[-1]} | {cell(o['text'])} | {', '.join(o['relevant']) or 'no'} |" for o in x["observations"]], ""]
        lead = lambda h: "; ".join(f"{h['leads'][r]['value']:+.1f}" if h["leads"][r] else "not linked" for r in x["risks"])
        obs = lambda ids: ", ".join(i.split("-")[-1] for i in ids) or "none"
        for title, pick in (("From the baseline step (written without seeing the working hypotheses)", lambda h: h["blind"]),
                            ("From the working step (written without seeing the baselines)", lambda h: not h["blind"])):
            rows = [h for h in hs if pick(h)]
            out += [f"### {title}", "", "| | Hypothesis | Leads to | Strength | Supported by | Weakened by | |", "| --- | --- | --- | --- | --- | --- | --- |"]
            for h in rows:
                notes = [*(["became a working hypothesis"] if h["blind"] and "working" in h["kind"].values() else []),
                         *(["no effect on the risk"] if not h["blind"] and "working" not in h["kind"].values() else []),
                         *(["also reached independently"] if h["independent"] and not h["blind"] else []), *sorted(set(h["label"].values())),
                         *(["check the wording"] if h["blind"] and VAGUE.search(h["text"]) else []), *(["conflicts with the context"] if h["warnings"] else [])]
                out.append(f"| {h['id']} | {cell(h['text'])} | {lead(h)} | {h['strength']:.2f} | {obs(h['for'])} | {obs(h['against'])} | {', '.join(notes)} |")
            out += ["" if rows else "None.", ""]
        out += ["### Refined and joined", ""]
        for v in x["moves"]:
            out += [f"- **{v['new']}** {cell(v['text'])} In place of {'; '.join(f'{o} ({cell(t)})' for o, t in v['old'].items())}. {cell(v['why'])} "
                    f"**{'Replaced ' + ', '.join(v['gone']) if v['gone'] else v['result'].capitalize()}**{': ' + cell(v['because']) if v['because'] else ''}."
                    + (f" It accounts for {obs(v['own'])}; " + ", ".join(f"{o} for {obs(s)}" for o, s in v["covers"].items()) + "." if v.get("covers") else "")]
        out += ["Nothing proposed." if not x["moves"] else "", *[f"- {b['observation'].split('-')[-1]} {cell(b['why'])}" for b in x["back"]], ""]
        for h in hs:
            if h["blind"] and "working" in h["kind"].values() or not h["blind"] and "working" not in h["kind"].values():
                out += [f"- {h['id']} leads to the risk {lead(h)}: " + " ".join(cell(v["reasoning"]) for v in h["leads"].values() if v)]
            out += [f"- {h['id']} conflicts with “{cell(w['context'])}”: {cell(w['reasoning'])}" for w in h["warnings"]]
        out.append("")
    out += ["## Facts that matter but were set aside", "", *([f"- {r['id']}: {cell(r['text'])} (risk: {cell(r['risk'])}) {cell(r['why'])}" for r in [*(x for x in s["rows"] if x["matters"]), *(x for x in s["signals"] if x["band"] != "none")] if not r["kept"]] or ["None."]), ""]
    out += ["## Links that are wrong", "", *([f"- {r['case']}: {cell(r['text'])} → {cell(r['risk'])} {r['value']}: {cell(r['reasoning'])}" for r in l["rows"] if not r["ok"]] or ["None."]), "",
            "## Warnings that are wrong", "", *([f"- {'missed' if r['conflict'] else 'false'}: {cell(r['text'])} {cell(r['quote'])} {cell(r['reasoning'])}" for r in c["rows"] if r["conflict"] != r["warned"]] or ["None."])]
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true", help="use the model configured in MISTABRA_*")
    ap.add_argument("--only", action="append", default=[], help=f"scenarios whose id contains this text (repeatable); default {', '.join(DEFAULT)}")
    ap.add_argument("--max-calls", type=int, default=700, help="stop after this many model calls (default 700)")
    ap.add_argument("--cache", help="SQLite file with answers to reuse")
    a = ap.parse_args(argv)
    reports = HERE / "reports"
    reports.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    s = Settings.from_env(max_calls=a.max_calls, **({"call_log": reports / f"{stamp}-generate-calls.jsonl"} if a.live else {"force_fake": True}))
    if a.cache:
        s = dataclasses.replace(s, cache_path=Path(a.cache))
    if a.live and not s.uses_real_llm:
        raise SystemExit("--live needs a configured model (MISTABRA_* variables or .env)")
    m = measure(Core(s), a.only)
    text = markdown(m, f"mistabra {mistabra.__version__}, model `{s.model if a.live else 'offline stand-in'}`, {m['calls']} calls, {m['seconds']} s.")
    (reports / f"{stamp}-generate.md").write_text(with_verdict(text), encoding="utf-8")
    (reports / f"{stamp}-generate.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print(text + f"\nReport: {reports / f'{stamp}-generate.md'}\n\n{verdict(text)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
