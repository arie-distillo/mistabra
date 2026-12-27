"""How a risk's baselines develop, observation by observation, without paying for full assessments.

    python -m testbed.baselines                                  # offline fake model: shows the flow only
    python -m testbed.baselines --live --only cold_store         # at most two calls per observation, plus the radars once

Per observation and risk: one triage call (fast model) and, only when no baseline on file explains it, one update
(reasoning model). As in a full run, triage sees the hypotheses the scenario states and the update never does; those a full
run would raise on the way are missing, so fewer observations count as relevant here. A full run updates only when a hypothesis is supported. Writes testbed/reports/<stamp>-baselines.md to read: is each
entry ONE specific everyday explanation that would mean the risk does not follow, or a restatement, a denial, a catch-all?
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from mistabra.core import Core, Hypothesis, Observation, OperationalContext, Settings, StoredTrajectory

from .scenario import discover

DEFAULT = ("cold_store", "miss_05", "flood_conjunction")


def develop(core: Core, sc, log=print) -> str:
    out = [f"## {sc.id}", ""]
    for risk in sc.mission.active_risks:
        hyps, obs, trs, outcome = [], [], [], {}
        stated = sc.operational.primaries(risk.id)
        out += [f"Risk: {risk.text.strip()}", "", "| Observation | Relevant | Explained by | Added |", "| --- | --- | --- | --- |"]
        for step in sc.steps:
            ep = step.episode
            op = OperationalContext(hypotheses=(*stated, *hyps), observations=tuple(obs), trajectories=tuple(trs))
            r = core.baseline_step(sc.mission, op, ep, risk, pointed=step.risk == risk.id)
            new = []
            for b in r["added"]:
                h = Hypothesis(id=f"B{len(hyps) + 1}", risk_id=risk.id, claim=b.claim, author="system", role="baseline", status="proposed")
                hyps.append(h)
                outcome[h.id] = b.ordinary_outcome
                new.append(f"{h.id}: {h.claim}")
            if r["relevant"]:
                obs.append(Observation(risk_id=risk.id, episode_id=ep.id, text=ep.text))
            # stands in for the assessment's rating, so that the entries that explain most are offered first
            trs += [StoredTrajectory(id=f"T{len(trs) + i}", episode_id=ep.id, hypothesis_id=hid, risk_id=risk.id, role="baseline", fit=0.5)
                    for i, hid in enumerate([*r["covered_by"], *(x.split(":")[0] for x in new)])]
            cell = lambda s: s.replace("|", "/").replace("\n", " ")
            out.append(f"| {cell(ep.text)} | {'yes' if r['relevant'] else 'no'} | {', '.join(r['covered_by'])} | {cell('<br>'.join(new))} |")
            log(f"  [{sc.id}] {step.label or ep.id}: " + ("not relevant" if not r["relevant"] else
                f"explained by {', '.join(r['covered_by'])}" if r["covered_by"] else f"{len(new)} added"))
        n = {h.id: sum(t.hypothesis_id == h.id for t in trs) for h in hyps}
        out += ["", f"Baselines at the end ({len(hyps)}, for {len(obs)} relevant observations):", ""]
        out += [f"- **{h.id}** ({n[h.id]} observations) {h.claim} *Ends in:* {outcome[h.id] or '-'}" for h in sorted(hyps, key=lambda h: -n[h.id])] + [""]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--live", action="store_true", help="use the model configured in .env (costs money)")
    ap.add_argument("--only", action="append", default=[], help=f"scenarios whose id contains this text (repeatable); default {', '.join(DEFAULT)}")
    ap.add_argument("--max-calls", type=int, default=80, help="stop after this many model calls (default 80)")
    a = ap.parse_args()
    settings = Settings.from_env(max_calls=a.max_calls, **({} if a.live else {"force_fake": True}))
    if a.live and not settings.uses_real_llm:
        raise SystemExit("--live needs a provider and key in .env")
    core = Core(settings)
    scenarios = [s for s in discover() if any(o in s.id for o in (a.only or DEFAULT))]
    if not scenarios:
        raise SystemExit(f"no scenario id contains {' or '.join(a.only)!r}")
    t0, parts = time.time(), []
    for sc in scenarios:
        print(f"{sc.id}: {len(sc.steps)} observations")
        parts.append(develop(core, sc))
    path = Path(__file__).resolve().parent / "reports" / f"{time.strftime('%Y%m%d-%H%M%S')}-baselines.md"
    path.parent.mkdir(exist_ok=True)
    head = f"# How the baselines develop\n\nProvider `{core.provider.name}`, model `{settings.model}`, fast `{settings.fast_model}`; {core.gw.stats['calls']} model calls, {time.time() - t0:.0f} s.\n"
    path.write_text(head + "\n" + "\n".join(parts), encoding="utf-8")
    print(f"{core.gw.stats['calls']} model calls. Report: {path}")


if __name__ == "__main__":
    main()
