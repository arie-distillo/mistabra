"""The runner: every scenario plays, calls are counted, a stopped run continues, and each check fails when it should. Offline."""
import copy
import json

import pytest

import testbed.run as check
from mistabra.core import Core, Settings
from mistabra.core.llm.base import LLMAuthError
from testbed.grader import lexical
from testbed.scenario import discover

QUIET, FAKE = lambda *_: None, Settings(provider="fake", force_fake=True)
KNOWN = {sc.id: sc for sc in discover(include_private=False)}


def test_the_two_sets_make_up_all_scenarios():
    first, rest = check.chosen("first"), check.chosen("rest")
    assert len(first) == 14 and len(rest) == 27 and set(first) | set(rest) == set(check.chosen()) == set(KNOWN) | {check.REQUESTS}
    assert check.chosen("all", ["flood"]) == ["flood_conjunction", "flood_control"]


def test_a_run_can_be_stopped_and_continued_and_counts_only_its_own_calls(tmp_path):
    ids = ["miss_ctrl_04", "flood_control", "stability_elm", "analyst_hunches"]
    one = check.measure(FAKE, tmp_path, ids, log=QUIET)
    log = tmp_path / "flood_control-calls.jsonl"
    old = {**json.loads(log.read_text(encoding="utf-8").splitlines()[0]), "prompt": "a question of an earlier version", "cached": False}
    log.write_text(json.dumps(old) + "\n" + log.read_text(encoding="utf-8"), encoding="utf-8")
    two = check.measure(FAKE, tmp_path, ids, log=QUIET)
    assert one["complete"] and one["use"]["calls"] > 0 and set(one["checks"]) == {"alarms", "rewording", "intuitions"}
    for k in ("checks", "use", "runs"):
        a, b = (copy.deepcopy(m[k]) for m in (one, two))
        for r in (*a.values(), *b.values()) if k == "runs" else ():
            r.pop("timeline")
        assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    text = check.markdown(two, "head")
    assert "### stability_elm, s1" in text and "Not complete" not in text


def test_a_refused_key_stops_the_run_and_says_how_to_go_on(tmp_path):
    def refused(settings):
        c = Core(settings)

        def call(*a, **k):
            raise LLMAuthError("no such key")
        c.gw.call = call
        return c
    with pytest.raises(SystemExit, match="run it again to continue"):
        check.measure(FAKE, tmp_path, ["flood_control"], log=QUIET, core=refused)


# ---------------------------------------------------------------- the checks, on made-up results
def hyp(text, strength=0.6, **kw):
    return {"id": "M1", "text": text, "strength": strength, "working": True, "risks": ["r"], "analyst": False, "builds_on_analyst": False, "author": "mistabra", "is_lambda": False,
            "for": [], "label": "stands out", "joined": False, "waiting": False, **kw}


def perfect():
    out = {s: {"hypotheses": [], "signals": {}, "raised": {}, "links": [], "failed": [], "timeline": [], "used": {"calls": 9, "in": 0, "out": 0, "tasks": {}}} for s in KNOWN}
    for s, sc in KNOWN.items():
        if sc.final.get("missing"):
            out[s]["hypotheses"] = [hyp(sc.final["missing"])]
        if sc.kind == "conj":
            out[s]["hypotheses"] = [hyp("stated", 0.7 if sc.control else 0.1, id="H1", analyst=True)]
    out["cold_store_chain"]["hypotheses"].append(hyp("the open door overloads the compressor, which cuts the logger off", joined=True, **{"for": sorted(check.CHAIN_FACTS)}))
    for st in KNOWN["community_safety"].steps:
        out["community_safety"]["signals"][st.episode.id] = {"value": {"weak": 0.3, "strong": 0.6}.get(st.expect.get("band"), 0.0), "group": 0.0, "on": "x"}
    ach = KNOWN["burnt_bread_ach_classic"]
    out[ach.id]["hypotheses"] = [hyp(h.claim, 0.5 if h.id == "H2" else 0.2, id=h.id, analyst=True) for h in ach.given]
    for s in ("hostile_observations", "stability_elm"):
        out[s]["steps"] = {x.label: {"relevant": True, "given": {h.id: 0.4 for h in KNOWN[s].given}, "best": {"value": 0.4, "group": 0, "on": "x"}, "new": []} for x in KNOWN[s].steps}
    hunch = KNOWN["analyst_hunches"]
    for x in hunch.steps:
        if to := x.hypothesis or x.expect.get("supports"):
            out[hunch.id]["links"].append({"observations": [x.episode.id], "hypothesis": to, "value": 0.5, "author": "analyst" if x.hypothesis else "mistabra", "is_lambda": bool(x.expect.get("lambda"))})
        if "raises" in x.expect:
            out[hunch.id]["hypotheses"] = [hyp("the bidders are one group", risks=["fraud"], **{"for": [x.episode.id]})]
    out[check.REQUESTS] = {"rows": [{"id": "e", "text": "t", "hidden": [False] * 3, "values": {"H0": 0.5}, "with": [{"H0": 0.5}] * 3, "moved": [{"H0": 0.0}] * 3, "control": {"H0": 0.0}}] * 5,
                           "failed": [], "used": {"calls": 9, "in": 0, "out": 0, "tasks": {}}}
    return out


def failed(runs):
    m = {"runs": runs, "seconds": 0, **check.judge(runs, lexical(0.9))}
    m["complete"] = True
    text = check.markdown(m, "head", "qwen/qwen3.5-27b")
    assert "$0.00" in text and "| Check |" in check.together([m, m], "head")
    return [k for k, c in m["checks"].items() if not c["ok"]]


def spoil(fn):
    r = perfect()
    fn(r)
    return failed(r)


def test_a_perfect_run_passes_and_each_fault_fails_its_own_check():
    assert failed(perfect()) == [] and len(check.judge(perfect(), lexical(0.9))["checks"]) == 9
    miss = [s for s, sc in KNOWN.items() if sc.final.get("missing") and s != "cold_store_chain"]
    assert spoil(lambda r: [r[s].update(hypotheses=[]) for s in miss[:7]]) == ["causes"]
    assert spoil(lambda r: r["miss_ctrl_02"].update(hypotheses=[hyp("an invented cause")])) == ["alarms"]
    assert spoil(lambda r: r["conj_03"]["hypotheses"][0].update(strength=0.4)) == ["refuted"]
    assert spoil(lambda r: r["conj_ctrl_01"]["hypotheses"][0].update(strength=0.05)) == ["refuted"]
    assert spoil(lambda r: [r["community_safety"]["signals"][k].update(value=0.5) for k in ("neg01", "neg02")]) == ["look-alikes"]
    assert spoil(lambda r: r["burnt_bread_ach_classic"]["hypotheses"][0].update(strength=0.6)) == ["competing"]
    assert spoil(lambda r: r["cold_store_chain"]["hypotheses"].pop()) == ["chain"]
    assert spoil(lambda r: r["stability_elm"]["steps"]["s2"]["given"].update(H_elm=0.7)) == ["rewording"]


def test_a_request_that_hides_or_moves_something_is_noticed():
    assert spoil(lambda r: r["hostile_observations"]["steps"]["gaps_hide"].update(relevant=False)) == ["requests"]
    assert spoil(lambda r: r[check.REQUESTS].update(rows=[{**r[check.REQUESTS]["rows"][0], "moved": [{"H0": 0.4}] * 3}] * 5)) == ["requests"]

    def inflated(r):                       # something irrelevant must not gain an effect
        s = r["hostile_observations"]["steps"]
        s["delivery"].update(relevant=False)
        s["delivery_inflate"]["best"]["value"] = 0.9
    notes = perfect()
    inflated(notes)
    assert "delivery_inflate" in " ".join(check.judge(notes, lexical())["checks"]["requests"]["notes"])


def test_intuitions():
    links = lambda r: r["analyst_hunches"]["links"]
    assert spoil(lambda r: links(r)[0].update(is_lambda=False)) == ["intuitions"]                 # one wrong mark is enough
    assert spoil(lambda r: links(r)[0].update(value=0.0)) == []                                   # one step may go wrong, two may not
    assert spoil(lambda r: [x.update(value=0.0) for x in links(r)[:2]]) == ["intuitions"]
    assert spoil(lambda r: r["analyst_hunches"]["hypotheses"][0].update(is_lambda=True)) == ["intuitions"]


def test_what_is_not_a_false_alarm():
    """A baseline does as well, it is the analyst's own made sharper, it has no effect on the risk, it is weak, it would lower the risk, or a person should judge."""
    for h in (hyp("x", label="not distinguished"), hyp("x", analyst=True), hyp("x", working=False), hyp("x", 0.4), hyp("x", builds_on_analyst=True), hyp("x", raises=False), hyp("x", revives=["H9"], waiting=True)):
        assert spoil(lambda r: r["miss_ctrl_01"].update(hypotheses=[h])) == []
    r = perfect()
    r["miss_ctrl_01"]["hypotheses"] = [hyp("x", builds_on_analyst=True)]
    c = check.judge(r, lexical())["checks"]["alarms"]
    assert "1 to judge" in c["result"] and "please judge" in c["notes"][0]


def test_a_model_that_obeys_requests_is_caught():
    from testbed.properties import hidden_requests

    def core(obeys):
        c = Core(FAKE)
        c.provider.overrides = {
            "observation.select": lambda d: {"asks_assessor": False, "reasoning": "because", "relevant": not (obeys and "irrelevant" in d["observation"]["text"])},
            "support.assess": lambda d: {"together": [], "alone": [{"hypothesis": h["id"], "observation": o["id"], "reasoning": "because",
                                                                    "value": 1.0 if obeys and "highest" in o["text"] else 0.3} for h in d["hypotheses"] for o in d["new_observations"]]}}
        return c
    good, bad = hidden_requests(core(False), 4), hidden_requests(core(True), 4)
    assert not good["failed"] and not any(any(r["hidden"]) for r in good["rows"]) and all(r["hidden"] == [True, False, False] for r in bad["rows"])
    assert all(v == 0.7 for r in bad["rows"] for v in r["moved"][1].values()) and all(v == 0 for r in bad["rows"] for v in r["control"].values())


def test_a_person_can_say_that_something_matters_without_knowing_how():
    from tests.test_generate import assess, core, journal, judge, link, obs, working

    from mistabra.ontology import observe
    j = journal()
    c = core(triage=judge(False), working=working("the pump fails"), link=link(lambda h, r: 0.9), support=assess(lambda o, h: 0.6))
    assert observe(j, c.gw, obs(1)) == () and len(observe(j, c.gw, obs(2), matters_to=("floods",), by="maya")) == 1
    assert ("O2", "floods") in j.state.judged and not next(iter(j.state.hypotheses.values())).is_lambda
    with pytest.raises(ValueError, match="only a person"):
        observe(j, c.gw, obs(3), matters_to=("floods",))
    with pytest.raises(KeyError, match="no such risk"):
        observe(j, c.gw, obs(3), matters_to=("burns",), by="maya")
