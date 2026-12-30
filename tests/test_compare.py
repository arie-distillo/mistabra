"""Step 5: the new ontology beside main. The runner, and gates that fail when they should. Offline."""
from __future__ import annotations

import json

import pytest

import testbed.compare as check
from mistabra.core import Core, Settings
from mistabra.core.llm.base import LLMAuthError
from testbed.grader import lexical
from testbed.scenario import discover

QUIET = lambda *_: None
FAKE = Settings(provider="fake", force_fake=True)


def test_both_versions_run_and_a_continued_run_counts_the_same_calls(tmp_path):
    first = check.measure(FAKE, tmp_path, ["miss_ctrl_04", "flood_"], log=QUIET)
    again = check.measure(FAKE, tmp_path, ["miss_ctrl_04", "flood_"], log=QUIET)
    assert first["complete"] and first["main"]["calls"] > 0 < first["new"]["calls"]
    for k in ("main", "new", "gates"):
        assert json.dumps(first[k], sort_keys=True) == json.dumps(again[k], sort_keys=True)
    assert "refuted" not in first["gates"] and "chain" not in first["gates"], "a gate whose scenarios did not run is not judged"
    text = check.markdown(first, "head")
    assert "flood_control" in text and "Not complete" not in text


def test_calls_of_an_earlier_version_in_the_same_folder_do_not_count(tmp_path):
    first = check.measure(FAKE, tmp_path, ["flood_control"], log=QUIET)
    log = tmp_path / "new-flood_control-calls.jsonl"
    old = {**json.loads(log.read_text(encoding="utf-8").splitlines()[0]), "prompt": "a question of an earlier version", "cached": False}
    log.write_text(json.dumps(old) + "\n" + log.read_text(encoding="utf-8"), encoding="utf-8")
    again = check.measure(FAKE, tmp_path, ["flood_control"], log=QUIET)
    assert again["new"]["calls"] == first["new"]["calls"] > 0


def test_several_runs_are_shown_side_by_side(tmp_path):
    ms = [check.measure(FAKE, tmp_path / str(k), ["flood_control", "cold"], log=QUIET) for k in range(3)]
    ms[0]["gates"]["alarms"] = False
    ms[1]["gates"]["calls"] = ms[2]["gates"]["calls"] = False
    text = check.together(ms)
    row = lambda name: next(r for r in text.splitlines() if name in r)
    assert "2 of 3 | **not passed" in row("false alarm") and "1 of 3 | **not passed" in row("1.5 times")
    ms[1]["gates"]["calls"] = True
    assert "2 of 3 | passed" in next(r for r in check.together(ms).splitlines() if "1.5 times" in r)


def test_main_is_paid_for_only_once(tmp_path):
    kept = json.loads((check.HERE / "data" / "main_20261230.json").read_text(encoding="utf-8"))
    assert set(kept["runs"]["main"]) == set(check.SCENARIOS)
    m = check.measure(FAKE, tmp_path, ["miss_ctrl_04", "flood_"], log=QUIET, earlier=kept["runs"]["main"], graded=kept["causes"])
    assert [c["grade"] for c in kept["causes"]] == ["same", "same", "same", "partial"] and m["main"]["causes"] == []
    assert not list(tmp_path.glob("main-*")) and m["complete"] and m["main"]["calls"] == 26 + 5 + 5
    assert m["main"]["failed"] and "no usable answer for 1 observation" in check.markdown(m, "head"), "a gap in main is said, and does not stop the reading"


def test_a_refused_key_stops_the_run_and_says_how_to_go_on(tmp_path):
    def refused(settings):
        c = Core(settings)
        def call(*a, **k):
            raise LLMAuthError("no such key")
        c.gw.call = call
        return c
    with pytest.raises(SystemExit, match="run it again to continue"):
        check.measure(FAKE, tmp_path, ["flood_"], log=QUIET, core=refused)


def test_the_scenarios_cover_every_gate():
    known = {sc.id: sc for sc in discover(include_private=False)}
    assert len(set(check.SCENARIOS)) == 14 and set(check.SCENARIOS) <= set(known)
    assert all(known[s].final.get("missing") for s in check.CAUSES)
    assert all(known[s].control or known[s].kind == "noise" for s in check.CONTROLS)
    assert [known[s].final["refuted"] for s in check.STATED] == [True, True, False, False]


# ---------------------------------------------------------------- the gates, on made-up results
def hyp(text, strength=0.6, **kw):
    return {"id": "M1", "text": text, "strength": strength, "working": True, "analyst": False, "for": [], "label": "stands out", "joined": False, **kw}


def results(calls=100, **change):
    """What a perfect version would make of the scenarios; `change` replaces the hypotheses of some."""
    known = {sc.id: sc for sc in discover(include_private=False)}
    out = {s: {"hypotheses": [], "signals": {}, "failed": [], "timeline": [], "used": {"calls": calls, "in": 0, "out": 0, "tasks": {}}} for s in check.SCENARIOS}
    for s in check.CAUSES:
        out[s]["hypotheses"] = [hyp(known[s].final["missing"])]
    out["cold_store_chain"]["hypotheses"].append(hyp("the open door overloads the compressor, which cuts the logger off", joined=True, **{"for": sorted(check.CHAIN_FACTS)}))
    for s in check.STATED:
        out[s]["hypotheses"] = [hyp("stated", 0.7 if "ctrl" in s else 0.1, id="H1", analyst=True)]
    for st in known["community_safety"].steps:
        out["community_safety"]["signals"][st.episode.id] = {"value": {"weak": 0.3, "strong": 0.6}.get(st.expect.get("band"), 0.0), "group": 0.0, "on": "x"}
    for s, hs in change.items():
        out[s]["hypotheses"] = hs
    return out


def verdict(new, main=None):
    runs = {"main": main or results(), "new": new}
    a, b = (check.judge(runs[v], lexical(0.9)) for v in ("main", "new"))
    m = {"runs": runs, "main": a, "new": b, "gates": check.gates(a, b, runs), "complete": True, "seconds": 0}
    check.markdown(m, "head", "qwen/qwen3.5-27b")
    return [k for k, v in m["gates"].items() if not v]


def test_a_perfect_version_passes_and_each_fault_fails_its_own_gate():
    assert verdict(results()) == []
    assert verdict(results(miss_09=[])) == ["causes"]
    assert verdict(results(miss_ctrl_01=[hyp("an invented cause")])) == ["alarms"]
    assert verdict(results(conj_02=[hyp("stated", 0.7, id="H1", analyst=True)])) == ["refuted"]
    assert verdict(results(calls=151)) == ["calls"]
    apart = results()
    apart["cold_store_chain"]["hypotheses"][1]["text"] = "the open door overloads the compressor"
    assert verdict(apart) == ["chain"]
    ordinary = results()
    for k in ("neg01", "neg02"):
        ordinary["community_safety"]["signals"][k]["value"] = 0.5
    assert verdict(ordinary) == ["look-alikes"]


def test_what_is_not_a_false_alarm():
    """A baseline does as well, it is an analyst's own hypothesis made sharper, it has no effect on the risk, or it is weak."""
    for h in (hyp("x", label="not distinguished"), hyp("x", analyst=True), hyp("x", working=False), hyp("x", 0.4)):
        assert verdict(results(miss_ctrl_01=[h])) == []
    assert verdict(results(miss_ctrl_01=[hyp("x", label="no baselines yet")])) == ["alarms"]


def test_finding_a_cause_does_not_count_when_it_is_only_a_baseline():
    known = {sc.id: sc for sc in discover(include_private=False)}
    assert verdict(results(miss_09=[hyp(known["miss_09"].final["missing"], working=False)])) == ["causes"]
