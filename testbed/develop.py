"""Does Mistabra join what belongs together, keep apart what does not, and find observations it set aside? (step 4 of the change plan)

    python -m testbed.develop                       # offline stand-in: shows the flow only
    python -m testbed.develop --live                # with the model configured in MISTABRA_*; about 50 calls

Gates, set in advance:
  joined       in at least 3 of 4 cases, one proposal takes the place of exactly the hypotheses that belong together
  apart        in at most 1 of 3 cases, separate causes are joined
  compared     at least 22 of 24 pairs of statements are judged rightly: does one say all that matters in the other? Only then is it a repeat, or
               replaced. No statement with another aim, person or object passes for a repeat
  found again  given the known cause of a "miss" scenario, at least 9 of 10 of the facts that lead to it are picked from those set aside
The whole flow, with replacements carried out, is played by `testbed.generate`.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import yaml

import mistabra
from mistabra.core import Core, Settings
from mistabra.ontology.develop import propose
from mistabra.ontology.generate import Draft, compare
from mistabra.ontology.observe import look_again

from .generate import _each, case
from .scenario import discover
from .verdict import verdict, with_verdict

HERE = Path(__file__).resolve().parent


def joining(core: Core, failed: list) -> list[dict]:
    def one(x):
        j = case([], [{"id": "r", "text": x["risk"]}])
        for n, t in enumerate(x["observations"], 1):
            j.add("observation_added", by="testbed", observation={"id": f"O{n}", "text": t})
            j.add("relevance_set", observation=f"O{n}", risk="r", relevant=True)
        for h, (text, obs) in x["hypotheses"].items():
            j.add("hypothesis_added", hypothesis={"id": h, "text": text})
            j.add("leads_to_set", leads_to={"hypothesis": h, "risk": "r", "value": 0.8, "reasoning": "given"})
            for n in range(1, len(x["observations"]) + 1):
                j.add("support_set", support={"observations": [f"O{n}"], "hypothesis": h, "value": 0.7 if n in obs else 0.0, "reasoning": "given"})
        got = propose(core.gw, j.state, "r")
        joins = [sorted(p.old) for p in got if len(p.old) > 1]
        return {"id": x["id"], "expect": x["expect"], "joins": joins, "ok": joins == ([sorted(x["expect"])] if x["expect"] else []),
                "proposals": [{"text": p.text, "old": p.old, "why": p.why} for p in got], "hypotheses": {h: t for h, (t, _) in x["hypotheses"].items()}}
    return _each(core, one, yaml.safe_load((HERE / "data" / "develop_cases.yaml").read_text(encoding="utf-8")), failed)


def comparing(core: Core, failed: list) -> list[dict]:
    def one(x):
        j = case([], [{"id": "r", "text": "The matter ends badly."}])
        j.add("hypothesis_added", hypothesis={"id": "B", "text": x["b"]})
        got = compare(core.gw, j.state, [Draft(x["a"], "given", False)], ("B",)).get((0, "B"))
        want = (x["a_says_b"], x["b_says_a"])
        return {**x, "got": got, "ok": got == want, "false_repeat": got == (True, True) != want}
    return _each(core, one, yaml.safe_load((HERE / "data" / "compare_pairs.yaml").read_text(encoding="utf-8")), failed)


def again(core: Core, failed: list) -> list[dict]:
    def one(sc):
        j = case([], [{"id": "r", "text": sc.mission.active_risks[0].text.strip()}])
        for s in sc.steps:
            j.add("observation_added", by="testbed", observation={"id": s.episode.id, "text": s.episode.text, "source": s.episode.source})
            j.add("relevance_set", observation=s.episode.id, risk="r", relevant=False)
        j.add("hypothesis_added", hypothesis={"id": "H", "text": sc.final["missing"].strip()})
        found = look_again(core.gw, j.state, ("H",))
        return [{"id": s.episode.id, "text": s.episode.text, "cause": sc.final["missing"].strip(), "matters": s.expect["role"] == "cluster_member", "found": s.episode.id in found,
                 "why": found.get(s.episode.id, ("", ""))[1]} for s in sc.steps]
    cases = [sc for sc in discover(include_private=False) if sc.final.get("missing") and all(s.expect.get("role") for s in sc.steps)]
    return [r for x in _each(core, one, cases, failed) for r in x]


def measure(core: Core) -> dict:
    failed, t0 = [], time.time()
    js, ag, ps = joining(core, failed), again(core, failed), comparing(core, failed)
    yes, no = [x for x in js if x["expect"]], [x for x in js if not x["expect"]]
    facts, rest = [r for r in ag if r["matters"]], [r for r in ag if not r["matters"]]
    c = {"joined": sum(x["ok"] for x in yes), "to_join": len(yes), "wrongly": sum(bool(x["joins"]) for x in no), "apart": len(no),
         "found": sum(r["found"] for r in facts), "facts": len(facts), "extra": sum(r["found"] for r in rest), "rest": len(rest),
         "compared": sum(p["ok"] for p in ps), "pairs": len(ps), "false_repeats": sum(p["false_repeat"] for p in ps)}
    return {"cases": js, "again": ag, "pairs": ps, "counts": c, "failed": failed, "calls": core.gw.stats["calls"], "seconds": round(time.time() - t0),
            "gates": {"joined": c["joined"] >= 3, "apart": len(no) == 3 and c["wrongly"] <= 1, "compared": c["compared"] >= 22 and not c["false_repeats"],
                      "found_again": len(facts) > 0 and c["found"] >= 0.9 * len(facts)}}


def markdown(m: dict, head: str) -> str:
    ok, cell = (lambda x: "passed" if x else "**not passed**"), (lambda s: str(s).replace("|", "/").replace("\n", " "))
    c, g = m["counts"], m["gates"]
    out = ["# Refining, joining and looking again (step 4 of the change plan)", "", head, "", "| Part | Result | Gate | |", "| --- | --- | --- | --- |",
           f"| Hypotheses that belong together are joined | {c['joined']} of {c['to_join']} | 3 of 4 | {ok(g['joined'])} |",
           f"| Separate causes are joined by mistake | {c['wrongly']} of {c['apart']} | at most 1 | {ok(g['apart'])} |",
           f"| Pairs of statements rightly compared | {c['compared']} of {c['pairs']}; taken for a repeat by mistake: {c['false_repeats']} | 22 of 24, no mistaken repeat | {ok(g['compared'])} |",
           f"| Facts set aside are found again | {c['found']} of {c['facts']} (others picked too: {c['extra']} of {c['rest']}) | 9 of 10 | {ok(g['found_again'])} |", ""]
    if m["failed"]:
        out += [f"**Not complete:** {len(m['failed'])} questions failed.", *[f"- {cell(f)}" for f in m["failed"][:8]], ""]
    for x in m["cases"]:
        out += [f"## {x['id']}: {'as expected' if x['ok'] else '**not as expected**'}", "", *[f"- {h}: {cell(t)}" for h, t in x["hypotheses"].items()], ""]
        out += [f"- proposed in place of {', '.join(p['old'])}: **{cell(p['text'])}** {cell(p['why'])}" for p in x["proposals"]] or ["Nothing proposed."]
        out.append("")
    yn = lambda v: "no answer" if v is None else " and ".join(("first says all of the second" if v[0] else "first does not", "second says all of the first" if v[1] else "second does not"))
    out += ["## Pairs wrongly compared", "", *([f"- “{cell(p['a'])}” / “{cell(p['b'])}”: {yn(p['got'])}; right: {yn((p['a_says_b'], p['b_says_a']))}" for p in m["pairs"] if not p["ok"]] or ["None."]), ""]
    out += ["## Facts not found again", "", *([f"- {r['id']}: {cell(r['text'])} (cause: {cell(r['cause'])})" for r in m["again"] if r["matters"] and not r["found"]] or ["None."])]
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true", help="use the model configured in MISTABRA_*")
    ap.add_argument("--strict", action="store_true", help="end with an error if a check failed")
    ap.add_argument("--cache", help="SQLite file with answers to reuse")
    a = ap.parse_args(argv)
    reports = HERE / "reports"
    reports.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    s = Settings.from_env(max_calls=90, **({"call_log": reports / f"{stamp}-develop-calls.jsonl"} if a.live else {"force_fake": True}))
    if a.cache:
        s = dataclasses.replace(s, cache_path=Path(a.cache))
    if a.live and not s.uses_real_llm:
        raise SystemExit("--live needs a configured model (MISTABRA_* variables or .env)")
    m = measure(Core(s))
    text = markdown(m, f"mistabra {mistabra.__version__}, model `{s.model if a.live else 'offline stand-in'}`, {m['calls']} calls, {m['seconds']} s.")
    (reports / f"{stamp}-develop.md").write_text(with_verdict(text), encoding="utf-8")
    (reports / f"{stamp}-develop.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print(text + f"\nReport: {reports / f'{stamp}-develop.md'}\n\n{verdict(text)}")
    return int(a.strict and "FAILED" in verdict(text))


if __name__ == "__main__":
    raise SystemExit(main())
