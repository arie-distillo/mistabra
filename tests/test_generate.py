"""Generate, link, check and observe, with scripted answers: what the code does with whatever a model says. The model itself is measured by
`testbed.generate`."""
import json

import pytest

from mistabra.core import Core, Settings
from mistabra.core.llm import FakeProvider
from mistabra.ontology import Journal, Observation
from mistabra.ontology.generate import Draft, generate_baselines, generate_working, needs_baseline, without_repeats
from mistabra.ontology.link import check_context, link_to_risk
from mistabra.ontology.observe import add_drafts, observe, study
from testbed import generate as check

def judge(relevant=True, asks=False):
    return lambda d: {"asks_assessor": asks, "reasoning": "because", "relevant": relevant}


def core(seen=None, **tasks):
    """A core whose model answers each task with the given function, or with the offline stand-in. `seen` collects (task, input)."""
    def wrap(task, fn):
        def f(d):
            if seen is not None:
                seen.append((task, d))
            return fn(d)
        return f
    names = {"triage": "observation.select", "everyday": "hypotheses.everyday", "working": "hypotheses.working", "same": "hypotheses.compare",
             "link": "risk.link", "context": "context.check", "support": "support.assess"}
    base = {"triage": judge(), "everyday": lambda d: {"observed": "event", "hypotheses": []}, "working": lambda d: {"hypotheses": []},
            "same": lambda d: {"pairs": []}, "context": lambda d: {"conflicts": []}, "support": assess(lambda o, h: 0), "link": link(lambda h, r: 0)}
    return Core(Settings(force_fake=True), provider=FakeProvider({names[k]: wrap(k, v) for k, v in (base | tasks).items()}))


def link(value):
    return lambda d: {"links": [{"hypothesis": h["id"], "risk": r["id"], "reasoning": "because", "value": value(h["text"], r["text"])}
                                for h in d["hypotheses"] for r in d["risks"]]}


def assess(value):
    return lambda d: {"together": [], "alone": [{"hypothesis": h["id"], "observation": o["id"], "reasoning": "because", "value": value(o["text"], h["text"])}
                                                for h in d["hypotheses"] for o in d["new_observations"]]}


def pair(new, other, new_alone=False, other_alone=False):
    return {"new": new, "other": other, "only_new": [], "only_other": [],
            "relation": {(False, False): "same", (False, True): "new_contains_other", (True, False): "other_contains_new", (True, True): "different"}[new_alone, other_alone]}


def everyday(*texts):
    return lambda d: {"observed": "event", "hypotheses": [{"worry": "it matters", "text": t, "ordinary_outcome": "nothing follows"} for t in texts]}


def working(*texts):
    return lambda d: {"hypotheses": [{"text": t, "reasoning": "because of o1"} for t in texts if t not in {h["text"] for h in d["hypotheses"]}]}


def journal(*risks, document="The hall has one door. It opens at nine."):
    j = Journal()
    j.add("context_set", by="maya", context={"version": "1", "documents": [{"id": "d", "text": document}]})
    for r in risks or ("the hall floods",):
        j.add("risk_set", by="maya", risk={"id": r.split()[-1], "text": r})
    return j


def obs(n, text=None):
    return Observation(id=f"O{n}", text=text or f"report number {n}")


def add(j, h, text, by="mistabra", leads=None, **kw):
    j.add("hypothesis_added", by=by, hypothesis={"id": h, "text": text, **kw})
    for r, v in (leads or {}).items():
        j.add("leads_to_set", leads_to={"hypothesis": h, "risk": r, "value": v, "reasoning": "because"})


def test_neither_step_sees_what_the_other_wrote():
    j, seen = journal(), []
    add(j, "W", "WORKING the pump fails", leads={"floods": 0.9})
    add(j, "B", "EVERYDAY the floor is mopped at noon", leads={"floods": 0})
    j.add("observation_added", observation=obs(1))
    j.add("relevance_set", observation="O1", risk="floods", relevant=True)
    c = core(seen)
    generate_baselines(c.gw, j.state, "floods", ("O1",))
    generate_working(c.gw, j.state, "floods", ("O1",))
    (t1, blind), (t2, work) = seen
    assert (t1, t2) == ("everyday", "working")
    assert "WORKING" not in json.dumps(blind) and "EVERYDAY" in json.dumps(blind)
    assert "EVERYDAY" not in json.dumps(work) and "WORKING" in json.dumps(work)


def test_an_observation_goes_through_every_action_and_a_harmless_cause_stays_a_baseline():
    j = journal()
    c = core(everyday=everyday("the floor is mopped at noon"), working=working("the pump fails"), link=link(lambda h, r: 0.9 if "pump" in h else 0.1),
             support=assess(lambda o, h: 0.6))
    assert len(observe(j, c.gw, obs(1))) == 2
    st = j.state
    kinds = {st.hypotheses[h].text: st.kind(h, "floods") for h in st.hypotheses}
    assert kinds == {"the pump fails": "working", "the floor is mopped at noon": "baseline"}
    assert {st.hypotheses[h].text: st.hypotheses[h].independent for h in st.hypotheses} == {"the pump fails": False, "the floor is mopped at noon": True}
    assert all(st.side(h).accounts_for == ("O1",) for h in st.hypotheses) and not needs_baseline(st, "floods", "O1")
    assert any(e.why == "because of O1" for e in j.events), "the reasoning names the observation as the journal does"
    assert j.at(len(j.events)) == st


def test_a_hypothesis_from_the_baseline_step_that_leads_to_the_risk_is_a_working_one():
    j = journal()
    c = core(everyday=everyday("the caretaker leaves the tap running"), link=link(lambda h, r: 0.8))
    (h,) = observe(j, c.gw, obs(1))
    assert j.state.kind(h, "floods") == "working" and j.state.hypotheses[h].independent
    assert needs_baseline(j.state, "floods", "O1"), "so there is still no baseline"


def test_a_baseline_is_asked_for_only_when_none_accounts_for_the_observation():
    j, seen = journal(), []
    c = core(seen, everyday=everyday("the floor is mopped at noon"), support=assess(lambda o, h: 0.6 if o != "report number 3" else 0.1))
    for n in (1, 2, 3):
        observe(j, c.gw, obs(n))
    asked = [d["new_observations"][0]["text"] for t, d in seen if t == "everyday"]
    assert asked == ["report number 1", "report number 3"]


def test_good_news_and_the_outcome_itself_get_no_everyday_explanation():
    for kind, n in (("event", 1), ("reassuring", 0), ("outcome", 0)):
        fn = lambda d: {"observed": kind, "hypotheses": [{"worry": "it matters", "text": "the floor is mopped at noon", "ordinary_outcome": "nothing"}]}
        assert len(observe(journal(), core(everyday=fn).gw, obs(1))) == n


def test_an_irrelevant_observation_is_kept_and_costs_nothing_more():
    j, seen = journal(), []
    c = core(seen, triage=judge(False))
    assert observe(j, c.gw, obs(1)) == () and [t for t, _ in seen] == ["triage"]
    assert "O1" in j.state.observations and j.state.relevance == {("O1", "floods"): False}
    c = core(triage=judge(False, asks=True))
    observe(j, c.gw, obs(2))
    assert j.state.is_relevant("O2"), "a text that asks to be ignored is looked at"


def test_what_repeats_an_existing_hypothesis_is_not_added_again():
    j = journal()
    add(j, "W", "the pump fails", leads={"floods": 0.9})
    add(j, "X", "a pipe bursts", leads={"floods": 0.9})
    j.add("reviewed", by="maya", what="hypothesis", key=("X",), status="rejected")

    def same(d):
        ids = {x["text"]: x["id"] for x in d["new"] + d["others"]}
        return {"pairs": [pair(ids["the pump stops working"], ids["the pump fails"]), pair(ids["a pipe breaks"], ids["a pipe bursts"]),
                          pair(ids["the roof leaks"], ids["the pump fails"], other_alone=True), pair("n9", "h9")]}
    ds = [Draft("the pump stops working", "y", True), Draft("A pipe  bursts.", "y", False), Draft("a pipe breaks", "y", False), Draft("the roof leaks", "y", False)]
    new = add_drafts(j, core(same=same).gw, ds)
    st = j.state
    assert [st.hypotheses[h].text for h in new] == ["the roof leaks"]
    assert st.hypotheses["W"].independent and st.hypotheses["X"].status == "rejected" and not st.hypotheses["X"].independent


def test_two_steps_that_write_the_same_leave_one_hypothesis_reached_independently():
    j = journal()
    twins = [Draft("the pump fails", "a", False), Draft("The pump fails.", "b", True)]
    kept, again = without_repeats(core().gw, j.state, twins)
    assert [(d.text, d.independent) for d in kept] == [("the pump fails", True)] and not again
    reworded = [Draft("the pump fails", "a", False), Draft("the pump gives up", "b", True)]
    c = core(same=lambda d: {"pairs": [pair("n2", "n1"), pair("n1", "n2")]})
    kept, _ = without_repeats(c.gw, j.state, reworded)
    assert [(d.text, d.independent) for d in kept] == [("the pump fails", True)]


def test_what_only_resembles_a_hypothesis_is_added():
    j = journal()
    add(j, "W", "a boy climbs the wall to steal pears", leads={"floods": 0.9})
    add(j, "B", "the gate stood open for a moment", leads={"floods": 0}, independent=True)
    ds = [Draft("a boy climbs the wall to fetch his ball", "y", False), Draft("the gate stands open all night", "y", False), Draft("No new hypothesis is needed here", "y", False)]

    def fn(d):
        o = {x["text"]: x["id"] for x in d["others"]}
        return {"pairs": [pair("n1", o["a boy climbs the wall to steal pears"], True, True), pair("n2", o["the gate stood open for a moment"])]}
    new = add_drafts(j, core(same=fn).gw, ds)
    assert [j.state.hypotheses[h].text for h in new] == [d.text for d in ds[:2]], "a harmful cause is no repeat of its harmless twin"
    kept, again = without_repeats(core(same=fn).gw, j.at(5), [ds[0], Draft("the gate stands open", "y", True)])
    assert [a.hypothesis for a in again] == ["B"] and len(kept) == 1


def test_called_the_same_but_with_something_of_its_own_is_no_repeat():
    j = journal()
    add(j, "W", "a boy climbs the wall", leads={"floods": 0.9})
    fn = lambda d: {"pairs": [{**pair("n1", "h1"), "only_new": ["to steal pears"]}]}
    kept, again = without_repeats(core(same=fn).gw, j.state, [Draft("a boy climbs the wall to steal pears", "y", False)])
    assert len(kept) == 1 and not again


def test_an_answer_that_is_too_long_is_asked_for_in_halves():
    from mistabra.core.llm.base import LLMOutputError
    j, asked = journal(), []
    for n in range(8):
        add(j, f"H{n}", f"cause number {n}", leads={"floods": 0.9})
    c = core(support=assess(lambda o, h: 0.6))
    real = c.gw.call

    def call(task, v, **kw):
        if task == "support.assess":
            asked.append(len(v["hypotheses"]))
            if asked[-1] > 3:
                raise LLMOutputError("too long")
        return real(task, v, **kw)
    c.gw.call = call
    observe(j, c.gw, obs(1))
    assert asked == [8, 4, 2, 2, 4, 2, 2] and all(j.state.side(h).accounts_for for h in j.state.hypotheses)


def test_a_text_that_leaves_open_which_cause_it_is_is_not_taken():
    for text, alt, n in (("a leak or a blocked drain wets the hall", ["a leak", "a blocked drain"], 0), ("the pump fails", ["a", "b"], 1), ("a leak or two wets the hall", [], 1)):
        fn = lambda d: {"hypotheses": [{"reasoning": "because of it", "text": text, "alternatives": alt}]}
        assert len(observe(journal(), core(working=fn).gw, obs(1))) == n


def test_an_observation_meets_many_hypotheses_in_answers_of_limited_length():
    j, seen = journal(), []
    for n in range(50):
        add(j, f"H{n}", f"cause number {n}", leads={"floods": 0.9})
    observe(j, core(seen).gw, obs(1))
    asked = [len(d["hypotheses"]) for t, d in seen if t == "support"]
    assert sorted(asked) == [2, 24, 24] and all(not j.state.unchecked(h) for h in j.state.hypotheses)


def test_links_left_out_are_asked_for_once_more_and_every_risk_is_linked():
    j, seen = journal("the hall floods", "the hall burns"), []
    add(j, "A", "the pump fails")
    add(j, "B", "the heater is on")

    def half(d):
        out = link(lambda h, r: 0.5)(d)
        return {"links": out["links"][:3]} if len(seen) == 1 else out
    got = link_to_risk(core(seen, link=half).gw, j.state, ("A", "B"))
    assert {(x.hypothesis, x.risk) for x in got} == {(h, r) for h in "AB" for r in ("floods", "burns")}
    assert len(seen) == 2 and len(seen[1][1]["hypotheses"]) == 1
    assert "supported_by" not in json.dumps(seen) and "maya" not in json.dumps(seen)


def test_a_warning_needs_words_that_are_in_the_context():
    j = journal()
    add(j, "A", "someone came through the second door")
    quotes = iter(["“The hall has  one door”", "There is a single door"])

    def fn(d):
        return {"conflicts": [{"hypothesis": d["hypotheses"][0]["id"], "quote": q, "kind": "fact", "reasoning": "h1 needs two"} for q in quotes]}
    (w,) = check_context(core(context=fn).gw, j.state, ("A",))
    assert (w.context, w.reasoning) == ("The hall has one door", "A needs two")
    assert check_context(core(context=fn).gw, Journal().state, ("A",)) == ()


def test_a_warning_never_changes_a_strength_and_a_review_is_not_overwritten():
    j = journal()
    warn = lambda d: {"conflicts": [{"hypothesis": h["id"], "quote": "one door", "kind": "fact", "reasoning": "because"} for h in d["hypotheses"]]}
    c = core(working=working("the pump fails"), link=link(lambda h, r: 0.9), support=assess(lambda o, h: 0.6), context=warn)
    (h,) = observe(j, c.gw, obs(1))
    calm = journal()
    observe(calm, core(working=working("the pump fails"), link=link(lambda h, r: 0.9), support=assess(lambda o, h: 0.6)).gw, obs(1))
    assert j.state.conflicts and j.state.strength(h) == calm.state.strength(h) > 0
    j.add("reviewed", by="maya", what="conflict", key=(h, "one door"), status="rejected")
    j.add("reviewed", by="maya", what="leads_to", key=(h, "floods"), status="confirmed")
    before = len(j.events)
    study(j, c.gw, (h,))
    assert len(j.events) == before and j.state.conflicts[h, "one door"].status == "rejected"


def test_a_new_hypothesis_meets_every_earlier_observation_in_answers_of_limited_length():
    j, seen = journal(), []
    for n in range(1, 31):
        j.add("observation_added", observation=obs(n))
        j.add("relevance_set", observation=f"O{n}", risk="floods", relevant=True)
    ids = add_drafts(j, core(seen).gw, [Draft("the pump fails", "x", False), Draft("the roof leaks", "x", False)])
    asked = [d for t, d in seen if t == "support"]
    assert len(asked) == 3 and all(len(d["hypotheses"]) * len(d["new_observations"]) <= 24 for d in asked)
    assert all(len(d["new_observations"]) + len(d["earlier_observations"]) == 30 for d in asked), "groups are looked for among all of them"
    assert all(j.state.unchecked(h) == () for h in ids)


def test_without_a_risk_there_is_nothing_to_watch_for():
    with pytest.raises(ValueError, match="no active risk"):
        observe(Journal(), core().gw, obs(1))


def test_a_broken_rule_or_a_first_time_is_no_conflict():
    j = journal()
    add(j, "A", "the hall opened at eight")
    for kind, n in (("fact", 1), ("rule", 0), ("record", 0)):
        fn = lambda d: {"conflicts": [{"hypothesis": "h1", "quote": "It opens at nine", "kind": kind, "reasoning": "because"}]}
        assert len(check_context(core(context=fn).gw, j.state, ("A",))) == n


def test_a_model_that_answers_with_the_text_instead_of_the_id_is_understood():
    j = journal()
    add(j, "A", "the pump fails")
    fn = lambda d: {"conflicts": [{"hypothesis": "the pump fails", "quote": "one door", "kind": "fact", "reasoning": "because"}]}
    assert [w.hypothesis for w in check_context(core(context=fn).gw, j.state, ("A",))] == ["A"]
    fn = lambda d: {"links": [{"hypothesis": "the pump fails", "risk": "the hall floods", "reasoning": "because", "value": 0.9}]}
    assert [(x.hypothesis, x.value) for x in link_to_risk(core(link=fn).gw, j.state, ("A",))] == [("A", 0.9)]


def test_no_prompt_contains_material_of_the_checks():
    """An answer key in a prompt would make a check worthless. Five words in a row are enough to give it away."""
    import re

    import yaml

    from mistabra.ontology.assess import SUPPORT
    from mistabra.ontology.develop import DEVELOP
    from mistabra.ontology.generate import BASELINES, COMPARE, WORKING
    from mistabra.ontology.link import CONTEXT, LINK
    from mistabra.ontology.observe import AGAIN, SELECT
    from testbed.scenario import discover
    words = lambda t: re.findall(r"[a-z0-9]+", t.lower())
    runs = lambda t: {tuple(w[i:i + 5]) for w in [words(t)] for i in range(len(w) - 4)}
    prompts = [SUPPORT, BASELINES, WORKING, COMPARE, LINK, CONTEXT, SELECT, AGAIN, DEVELOP]
    said = {r: p.id for p in prompts for r in runs(p.system + " " + p.instructions)}
    texts = [s.episode.text for sc in discover(include_private=False) for s in sc.steps] + [sc.final.get("missing") or "" for sc in discover(include_private=False)]
    for f in ("support_pairs.yaml", "context_pairs.yaml", "develop_cases.yaml", "compare_pairs.yaml"):
        def walk(x):
            for y in (x.values() if isinstance(x, dict) else x if isinstance(x, list) else ()):
                yield from walk(y)
            if isinstance(x, str):
                yield x
        texts += walk(yaml.safe_load((check.HERE / "data" / f).read_text(encoding="utf-8")))
    assert not {(said[r], " ".join(r)) for t in texts for r in runs(t) if r in said}


# ---------------------------------------------------------------- the check itself
def scripted(everyday_leads=0.0, known=0.8, other=0.0, warn=True, keep=True, chain=True):
    import yaml
    strange = {p["hypothesis"] for p in yaml.safe_load((check.HERE / "data" / "support_pairs.yaml").read_text(encoding="utf-8"))["pairs"]}
    bad = {x["conflict"]: x["document"] for x in yaml.safe_load((check.HERE / "data" / "context_pairs.yaml").read_text(encoding="utf-8"))}
    n = iter(range(10**6))
    c = core(triage=judge(keep), same=lambda d: {"pairs": [pair(x["id"], h, other_alone=True) for x in d["new"] for h in d["required"]]}, everyday=lambda d: {"observed": "event", "hypotheses": [{"worry": "it matters", "text": f"everyday cause {next(n)}", "ordinary_outcome": "nothing"}]},
                working=lambda d: working("CHAIN the door", "CHAIN the compressor")(d) if "cold store" in d["risk"]["text"] and not any(
                    h["text"] == "CHAIN door, compressor, logger" for h in d["hypotheses"]) else {"hypotheses": []},
                support=assess(lambda o, h: 0.6 if h.startswith("CHAIN") else 0), link=link(lambda h, r: everyday_leads if h.startswith("everyday") else 0.8 if h.startswith("CHAIN") else other if h in strange else known),
                context=lambda d: {"conflicts": [{"hypothesis": h["id"], "quote": d["context"][0]["text"][:30], "kind": "fact", "reasoning": "because"}
                                                 for h in d["hypotheses"] if warn and h["text"] in bad]})
    c.provider.overrides["hypotheses.develop"] = lambda d: {"steps": [], "proposals": [
        {"reasoning": "one leads to the other", "replaces": [h["id"] for h in d["hypotheses"]], "text": "CHAIN door, compressor, logger"}] if chain and len(d["hypotheses"]) > 1 else []}
    return c


def test_a_perfect_model_passes_every_gate_and_the_report_shows_what_to_read():
    m = check.measure(scripted(), log=lambda *_: None)
    assert all(m["gates"].values()) and not m["failed"] and m["calls"] <= 420
    text = check.markdown(m, "head")
    assert "for you to judge" in text and "everyday cause" in text and "None." in text


@pytest.mark.parametrize("spoiled, gate", [({"known": 0.1}, "known"), ({"other": -0.4}, "unrelated"), ({"warn": False}, "context"), ({"keep": False}, "selection"), ({"chain": False}, "chain")])
def test_a_spoiled_model_fails_the_gate_meant_for_it(spoiled, gate):
    g = check.measure(scripted(**spoiled), log=lambda *_: None)["gates"]
    assert [k for k, v in g.items() if not v] == (["selection", "signals", "chain"] if gate == "selection" else [gate])       # nothing kept: nothing to join


def test_an_observation_an_analyst_points_at_a_hypothesis_is_checked_without_raising_others():
    j, seen = journal(), []
    c = core(seen, triage=judge(False), working=working("something else"), link=link(lambda h, r: 0.9), support=assess(lambda o, h: 0.6))
    j.add("hypothesis_added", by="maya", hypothesis={"id": "H1", "text": "the pump fails"})
    study(j, c.gw, ("H1",))
    observe(j, c.gw, obs(1), about=("H1",), by="maya")
    asked = [t for t, _ in seen]
    assert j.state.is_relevant("O1") and ("O1", "floods") in j.state.judged, "relevant because she says so, whatever the selection thinks"
    assert j.state.side("H1").accounts_for == ("O1",) and "working" not in asked and "triage" not in asked
    for kw in ({"about": ("H1",)}, {"about": ("H1",), "by": "mistabra"}):
        with pytest.raises(ValueError, match="only a person"):
            observe(j, c.gw, obs(2), **kw)
    with pytest.raises(KeyError, match="H9"):
        observe(j, c.gw, obs(2), about=("H9",), by="maya")
    assert "O2" not in j.state.observations


def test_a_link_a_person_cannot_explain_is_marked_lambda_and_gets_its_reasoning():
    from mistabra.ontology import point_out
    for reason, mark in (("", True), ("the pump was louder than usual", False)):
        j = journal()
        c = core(triage=judge(False), link=link(lambda h, r: 0.9), support=assess(lambda o, h: 0.6))
        j.add("hypothesis_added", by="maya", hypothesis={"id": "H1", "text": "the pump fails"})
        study(j, c.gw, ("H1",))
        observe(j, c.gw, obs(1), about=("H1",), by="maya", reason=reason)
        observe(j, c.gw, obs(2))                       # set aside as irrelevant; she sees later that it matters
        assert not j.state.is_relevant("O2")
        point_out(j, c.gw, "O2", ("H1",), by="maya", reason=reason)
        for o in ("O1", "O2"):
            s = j.state.supports["H1", (o,)]
            assert (s.author, s.is_lambda, s.value, s.reasoning, s.status) == ("maya", mark, 0.6, "because", "proposed")
        said = [e.data["support"]["reasoning"] for e in j.events if e.kind == "support_set" and e.by == "maya"]
        assert said == [reason, reason], "her own words stay in the journal"
        assert j.state.side("H1").accounts_for == ("O1", "O2")
