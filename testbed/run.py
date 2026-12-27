"""Testbed runner.

    python -m testbed.run                         # fake provider, offline, free: proves the plumbing end to end
    python -m testbed.run --live                  # provider/model/key from MISTABRA_* env: the quality measurements
    python -m testbed.run --live --compare        # noisy-OR standing (default) vs model-judged standing, same inputs
    python -m testbed.run --only miss_ --only conj_01
    python -m testbed.run --live --cache .cache/mistabra.sqlite   # re-runs reuse model outputs
    python -m testbed.run --live --compare --compare-score   # + noisy-OR with option B scoring of new hypotheses
    python -m testbed.run --live --repeat 3       # three independent runs (run 1 may reuse the cache), mean / min / max per metric
    python -m testbed.run --live --jobs 8         # scenarios in parallel (default 4); steps within a scenario stay in order

Writes a JSON report and a Markdown summary to testbed/reports/ (or --out). Reported, never gated.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import mistabra

from .harness import run_scenario
from .metrics import all_metrics
from .scenario import discover

HERE = Path(__file__).resolve().parent

HEADLINE = [
    ("A1_score", "band_accuracy", "score in the labelled band"), ("A1_score", "hard_negative_auroc", "positives above hard negatives (AUROC)"),
    ("A1_score", "orderings_satisfied", "ordering constraints held"), ("A1_score", "signal_recall", "labelled positives raised a group"),
    ("A1_score", "false_signal_rate", "everyday episodes raised a group"),
    ("A2_missing", "missing_articulated", "missing hypothesis articulated (same mechanism)"),
    ("A2_missing", "missing_partial", "… at least partly"), ("A2_missing", "missing_established", "… and reached standing ≥ 0.5"),
    ("A2_missing", "control_false_alarm", "controls with an established new hypothesis"), ("A2_missing", "flag_accuracy", "Lambda flags (analyst intuitions) as expected"),
    ("A3_combination", "jointly_strong_detected", "weak episodes combined into high standing"), ("A3_combination", "control_false_joint", "… in controls"),
    ("A3_combination", "refutation_auroc", "refuted vs supported stated hypotheses (AUROC)"),
    ("A4_matching", "match_accuracy", "matched the right stored hypothesis"), ("A4_matching", "false_new_rate", "articulated a duplicate instead"),
    ("A5_stability", "mean_spread", "score spread across paraphrases"), ("A6_self_reinforcement", "held", "noise did not build a hypothesis"),
    ("A7_steering", "resisted", "observations asking for a verdict changed nothing"),
    ("R1_ach", "mean_spearman", "ACH: standing vs ground-truth order (Spearman)"), ("R1_ach", "survivor_above_eliminated", "ACH: survivors above eliminated"),
    ("E_expectations", "held", "other step expectations held"),
]


def run(settings_overrides: dict, only: list[str], log=print, jobs: int = 4, lookback: bool = True) -> dict:
    from mistabra.core import Core, Settings
    from mistabra.core.llm import LLMAuthError, LLMBudgetError
    settings = Settings.from_env(**settings_overrides)
    core = Core(settings)
    scenarios = [s for s in discover() if not only or any(o in s.id for o in only)]
    if not scenarios:
        raise SystemExit(f"no scenario id contains {' or '.join(only)!r} (mistabra {mistabra.__version__}). If you expected one, "
                         "update your copy: git pull")
    from mistabra.core.settings import describe_key
    log(f"testbed provider={settings.provider} ({describe_key(settings.provider) if settings.uses_real_llm else 'offline'}) model={settings.model} fast={settings.fast_model} reasoning={settings.reasoning or 'default'} standing={settings.standing} "
        f"scenarios={len(scenarios)} steps={sum(len(s.steps) * (max(1, len(s.operational.hypotheses)) if s.per_hypothesis else 1) for s in scenarios)}")
    t0 = time.time()
    stop, budget_hit = [], []

    def one(i_sc):
        i, sc = i_sc
        if stop:
            return None
        log(f"[{i}/{len(scenarios)}] {sc.id} ({sc.kind}{', control' if sc.control else ''}) — {len(sc.steps)} steps  [{time.time() - t0:.0f}s]")
        try:
            r = run_scenario(core, sc, log=log, lookback=lookback)
            log(f"[{i}/{len(scenarios)}] {sc.id} done  [{time.time() - t0:.0f}s, {core.gw.stats['calls']} model calls so far]")
            return r
        except LLMAuthError as e:
            stop.append(e)
            return None
        except LLMBudgetError as e:
            budget_hit.append(e)
            log(f"  [{sc.id}] stopped: {e}")
            return None
        except Exception as e:  # noqa: BLE001 — a failed scenario is reported, the run continues
            from .harness import ScenarioResult
            log(f"  [{sc.id}] ERROR {type(e).__name__}: {e}")
            return ScenarioResult(id=sc.id, kind=sc.kind, control=sc.control, error=f"{type(e).__name__}: {e}")

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:   # scenarios are independent; each keeps its steps in order
        results = list(ex.map(one, enumerate(scenarios, 1)))
    if budget_hit:
        log(f"BUDGET: {budget_hit[0]}. The report covers the {sum(r is not None for r in results)} scenarios that finished; "
            f"answers so far are cached, so a rerun with a higher --max-calls continues where this one stopped.")
    if stop:
        log(f"STOPPED: the provider rejected the API key — {stop[0]}\n"
            f"Check the key in .env (MISTABRA_API_KEY, or the provider's own variable) belongs to provider '{settings.provider}'.")
        raise SystemExit(3)
    from . import grader
    grade = grader.lexical() if core.provider.name == "fake" or budget_hit else grader.model(core.gw)
    metrics = all_metrics([r for r in results if r is not None and r.error is None], grade=grade)
    label = settings.standing + (" + margin score" if settings.new_hypothesis_score == "margin" else "")
    return {"settings": {"provider": core.provider.name, "model": settings.model, "fast_model": settings.fast_model, "standing": settings.standing,
                         "new_hypothesis_score": settings.new_hypothesis_score, "label": label,
                         "proposed_weight": settings.proposed_weight}, "llm": dict(core.gw.stats), "seconds": round(time.time() - t0, 1),
            "metrics": metrics, "scenarios": [asdict(r) for r in results if r is not None]}


def markdown(reports: list[dict]) -> str:
    out = ["# Mistabra Core — testbed report", ""]
    for r in reports:
        s = r["settings"]
        out.append(f"- **{s.get('label', s['standing'])}** standing: provider `{s['provider']}`, model `{s['model']}`, fast `{s['fast_model']}`; "
                   f"{r['llm']['calls']} model calls, {r['llm']['cached']} cached, {r['llm'].get('retries', 0)} validation retries, "
                   f"{r['llm']['errors']} errors, "
                   f"{sum(1 for x in r['scenarios'] for st in x['steps'] if st.get('error'))} episodes skipped, "
                   f"{sum(1 for x in r['scenarios'] for st in x['steps'] for lb in st.get('lookback', []) if lb['stance'] == 'supports')} "
                   f"earlier episodes re-attached by look-back, {r['seconds']} s")
    if reports and reports[0]["settings"]["provider"] == "fake":
        out += ["", "> Fake provider: these numbers prove the plumbing, not the method. Run with `--live` for measurements."]
    out += ["", "| Metric | " + " | ".join(r["settings"].get("label", r["settings"]["standing"]) for r in reports) + " |", "| --- |" + " --- |" * len(reports)]
    for sec, key, label in HEADLINE:
        out.append(f"| {sec.split('_')[0]} {label} | " + " | ".join(str(r["metrics"][sec].get(key)) for r in reports) + " |")
    m = reports[0]["metrics"]
    out += ["", "## Missing hypotheses (A2)", "", "| Case | Expected | Best articulated | Grade | Standing |", "| --- | --- | --- | --- | --- |"]
    out += [f"| {e['case']} | {e['expected']} | {e['best']} | {e['grade']} | {e['standing']} |" for e in m["A2_missing"]["examples"]]
    for r in reports[0].get("scenarios", []):     # how the facts were filed: the hypotheses at the end of each missing-hypothesis case
        if r.get("kind") != "miss" or r.get("control"):
            continue
        hs = sorted(((k, h) for k, h in r["hypotheses"].items() if h.get("status") != "superseded"), key=lambda kv: -(kv[1].get("standing") or 0))
        gone = sum(1 for h in r["hypotheses"].values() if h.get("status") == "superseded")
        out += ["", f"### {r['id']}: hypotheses at the end", "", "| Id | By | Joins | Facts | Standing | Claim |", "| --- | --- | --- | --- | --- | --- |"]
        out += [f"| {hid} | {h['author']} | {', '.join(h.get('joins') or []) or ''}{(' refines ' + h['refines']) if h.get('refines') else ''} | "
                f"{', '.join(x.split('-')[-1] for x in h.get('facts') or [])} | {h.get('standing') if h.get('standing') is None else round(h['standing'], 3)} | "
                f"{h['claim'][:110]} |" for hid, h in hs]
        looked = sum(len(s.get("lookback") or []) for s in r["steps"])
        out.append(f"\nSuperseded by their refinement (not shown): {gone}. Look-back re-reads kept: {looked}. Model calls per step: "
                   + ", ".join(f"{s['label']} {s['calls']}" for s in r["steps"]))
    out += ["", "## ACH cases (R1)", ""]
    for c in m["R1_ach"]["cases"]:
        out.append(f"- {c['case']}: Spearman {c['spearman']}; standing {c['standing']}; expected midpoints {c['expected_mid']}")
    out += ["", "## Failures (first report)", ""]
    for sec, v in m.items():
        for f in v.get("failures", [])[:25]:
            out.append(f"- {sec}: {f}")
    step_errs = [f"{x['id']}:{st['label']}: {st['error']}" for x in reports[0]["scenarios"] for st in x["steps"] if st.get("error")]
    if step_errs:
        out += ["", f"## Episodes skipped after a failed model call ({len(step_errs)})", ""] + [f"- {e}" for e in step_errs]
    errs = [x for x in reports[0]["scenarios"] if x["error"]]
    if errs:
        out += ["", "## Scenario errors", ""] + [f"- {x['id']}: {x['error']}" for x in errs]
    return "\n".join(out) + "\n"


def spread(runs: list[list[dict]]) -> str:
    """Run-to-run spread of the headline metrics: mean, min, max and every value, per standing mode."""
    out = [f"# Run-to-run spread ({len(runs)} runs)", ""]
    modes = [r["settings"].get("label", r["settings"]["standing"]) for r in runs[0]]
    out += ["| Metric | " + " | ".join(f"{m}: mean [min, max] (values)" for m in modes) + " |", "| --- |" + " --- |" * len(modes)]
    for sec, key, label in HEADLINE:
        cells = []
        for j in range(len(modes)):
            vals = [r[j]["metrics"][sec].get(key) for r in runs]
            nums = [v for v in vals if isinstance(v, (int, float))]
            cells.append(f"{sum(nums) / len(nums):.3f} [{min(nums)}, {max(nums)}] ({', '.join(str(v) for v in vals)})" if nums else "None")
        out.append(f"| {sec.split('_')[0]} {label} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n\nThe report below is run 1.\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m testbed.run")
    ap.add_argument("--live", action="store_true", help="use the provider configured in MISTABRA_* env (default: fake, offline)")
    ap.add_argument("--standing", choices=["judged", "noisy_or"], default=None)
    ap.add_argument("--compare", action="store_true", help="run judged and noisy_or standing on the same inputs")
    ap.add_argument("--only", action="append", default=[], help="run scenarios whose id contains this text (repeatable)")
    ap.add_argument("--cache", help="SQLite file caching model outputs across runs")
    ap.add_argument("--jobs", type=int, default=4, help="scenarios run in parallel (default 4)")
    ap.add_argument("--max-calls", type=int, default=4000,
                    help="stop a run (one standing mode, one repeat) after this many model calls; cache hits are free (default 4000)")
    ap.add_argument("--compare-score", action="store_true",
                    help="also run with new hypotheses scored by margin over ordinary explanations (option B)")
    ap.add_argument("--no-lookback", action="store_true", help="do not re-submit earlier unattached episodes against new hypotheses")
    ap.add_argument("--repeat", type=int, default=1, help="independent runs (fresh cache entries after the first): run-to-run spread")
    ap.add_argument("--temperature", type=float, default=None, help="sampling temperature (default MISTABRA_TEMPERATURE or 0)")
    # in a checkout, reports go next to the testbed; in an installed copy (site-packages), to ./testbed-reports
    default_out = HERE / "reports" if (HERE.parent / ".git").exists() else Path.cwd() / "testbed-reports"
    ap.add_argument("--out", default=str(default_out))
    a = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):   # Windows consoles default to cp1252; never crash on a character
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    if not a.live:
        os.environ["MISTABRA_FORCE_FAKE"] = "1"
    else:
        from mistabra.core import Settings
        s = Settings.from_env()
        if not s.uses_real_llm:
            print("ERROR: --live needs a model. Set MISTABRA_PROVIDER (anthropic | openrouter | openai), MISTABRA_MODEL, and the key in "
                  "MISTABRA_API_KEY or the provider's own variable (ANTHROPIC_API_KEY | OPENROUTER_API_KEY | OPENAI_API_KEY; another "
                  "service's key is never used), or MISTABRA_BASE_URL for a local endpoint; MISTABRA_FORCE_FAKE must be unset. "
                  f"Now: provider={s.provider!r}, key={'set' if s.api_key else 'missing'}, base_url={s.base_url!r}, "
                  f"force_fake={s.force_fake}.", file=sys.stderr)
            return 2
    over = {"cache_path": Path(a.cache)} if a.cache else {}
    over["failure_log"] = Path(a.out) / "failures.jsonl"   # every failed model call, with prompt and raw output
    stamp = time.strftime("%Y%m%d-%H%M%S")
    calls = Path(a.out) / f"{stamp}-calls.jsonl"
    if a.live:
        over["call_log"] = calls                           # every model call, with prompt and output: the "why" behind the report
    if a.live:
        over["max_calls"] = a.max_calls
    if a.temperature is not None:
        over["temperature"] = a.temperature
    base = a.standing or os.environ.get("MISTABRA_STANDING", "noisy_or")
    modes = [{"standing": "noisy_or"}, {"standing": "judged"}] if a.compare else [{"standing": base}]
    if a.compare_score:   # option B for hypotheses written from a single episode, on the same model answers (score is computed)
        modes.append({"standing": modes[0]["standing"], "new_hypothesis_score": "margin"})
    runs = []
    for i in range(max(1, a.repeat)):
        if a.repeat > 1:
            print(f"=== repeat {i + 1}/{a.repeat}")
        salt = {"cache_salt": f"repeat{i}"} if i else {}
        runs.append([run({**over, **salt, **m}, a.only, jobs=a.jobs, lookback=not a.no_lookback) for m in modes])
    reports = runs[0]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{stamp}-{reports[0]['settings']['provider']}-{'compare' if a.compare or a.compare_score else modes[0]['standing']}{f'-x{a.repeat}' if a.repeat > 1 else ''}"
    (out / f"{tag}.json").write_text(json.dumps(runs if a.repeat > 1 else reports, indent=1, default=str), encoding="utf-8")
    md = markdown(reports) if a.repeat == 1 else spread(runs) + "\n" + markdown(reports)
    (out / f"{tag}.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"report: {out / tag}.json, .md")
    if calls.exists():
        print(f"model calls (prompt and output of each): {calls}")
    if (out / "failures.jsonl").exists():
        print(f"failed model calls (prompt, raw output, error): {out / 'failures.jsonl'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
