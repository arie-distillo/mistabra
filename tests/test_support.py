"""Assess support, with scripted answers: what the code does with whatever a model says. The model itself is measured by `testbed.support`."""
import functools
import json

import pytest

from mistabra.core import Core, Settings
from mistabra.core.llm import FakeProvider
from mistabra.ontology import Journal, assess_support, record
from testbed import support as check


def journal():
    j = Journal()
    j.add("context_set", by="maya", context={"version": "1", "documents": [{"id": "d", "text": "The hall opens at nine."}]})
    j.add("risk_set", by="maya", risk={"id": "r", "text": "SECRET RISK"})
    for o in ("O1", "O2", "O3"):
        j.add("observation_added", observation={"id": o, "text": f"text of {o}", "credibility": 1})
        j.add("relevance_set", observation=o, risk="r", relevant=True)
    j.add("hypothesis_added", by="maya", hypothesis={"id": "H1", "text": "the door was left open"})
    j.add("hypothesis_added", hypothesis={"id": "H2", "text": "the cleaner opened it", "independent": True})
    return j


def answering(fn):
    """A core whose model answers with `fn(input, ids)`; ids maps a text to the neutral id it was shown under."""
    seen = []

    def reply(d):
        seen.append(d)
        ids = {x["text"]: x["id"] for x in d["earlier_observations"] + d["new_observations"] + d["hypotheses"]}
        return fn(d, ids)
    return Core(Settings(force_fake=True), provider=FakeProvider({"support.assess": reply})), seen


def full(d, value=0.4, skip=(), together=()):
    return {"alone": [{"hypothesis": h["id"], "observation": o["id"], "reasoning": "because", "value": value} for h in d["hypotheses"] if h["text"] not in skip
                      for o in d["new_observations"]], "together": list(together)}


def test_every_pair_is_recorded_with_its_reasoning_and_source():
    j = journal()
    core, seen = answering(lambda d, ids: full(d))
    a = assess_support(core.gw, j.state, ("O3",))
    assert len(record(j, a)) == 2 and not a.missing and len(seen) == 1
    s = j.state.supports["H1", ("O3",)]
    assert (s.value, s.reasoning, s.author, s.status) == (0.4, "because", "mistabra", "proposed")
    assert j.events[-1].why.startswith("support.assess v")
    assert "SECRET" not in json.dumps(seen) and "maya" not in json.dumps(seen) and '"H1"' not in json.dumps(seen)
    assert [o["text"] for o in seen[0]["new_observations"]] == ["text of O3"] and len(seen[0]["earlier_observations"]) == 2


def test_a_new_hypothesis_meets_all_earlier_observations_in_one_question():
    j = journal()
    core, seen = answering(lambda d, ids: full(d))
    record(j, assess_support(core.gw, j.state, j.state.unchecked("H2"), ("H2",)))
    assert len(seen) == 1 and j.state.unchecked("H2") == () and j.state.unchecked("H1") == ("O1", "O2", "O3")


def test_pairs_left_out_are_asked_for_once_more_and_then_stay_unchecked():
    j = journal()
    core, seen = answering(lambda d, ids: full(d, skip=("the cleaner opened it",) if len(seen) == 1 else ()))
    a = assess_support(core.gw, j.state, ("O3",))
    assert len(seen) == 2 and [h["text"] for h in seen[1]["hypotheses"]] == ["the cleaner opened it"] and not a.missing
    core, seen = answering(lambda d, ids: full(d, skip=("the cleaner opened it",)))
    a = assess_support(core.gw, j.state, ("O3",))
    record(j, a)
    assert len(seen) == 2 and a.missing == (("O3", "H2"),) and "O3" in j.state.unchecked("H2")


def test_a_group_replaces_its_members_and_an_invented_or_stale_one_is_left_out():
    def fn(d, ids):
        h, o = ids["the door was left open"], lambda n: ids[f"text of O{n}"]
        g = lambda obs, v: {"hypothesis": h, "observations": obs, "reasoning": "together", "value": v}
        return full(d, 0, together=[g([o(1), o(3)], -1), g([o(1), o(2)], 0.9), g([o(3), "o99"], 0.9), g([o(3), o(3)], 0.9)])
    j = journal()
    core, _ = answering(fn)
    record(j, assess_support(core.gw, j.state, ("O3",)))
    groups = [s for s in j.state.signals("H1") if s.from_group]
    assert [(s.observations, s.value) for s in groups] == [(("O1", "O3"), -1)]      # without a new one, an unknown id, one alone: no group


def test_reviewed_reworded_and_replaced_are_left_alone():
    j = journal()
    core, _ = answering(lambda d, ids: full(d))
    a = assess_support(core.gw, j.state, ("O3",))
    record(j, a)
    j.add("reviewed", by="maya", what="support", key=("H1", ("O3",)), status="rejected")
    assert [s.hypothesis for s in record(j, a)] == ["H2"]
    j.add("hypothesis_reworded", by="maya", hypothesis="H2", text="the cleaner opened it at eight")
    assert record(j, a) == ()


def test_an_answer_outside_the_scale_or_without_reasoning_is_sent_back():
    from pydantic import ValidationError

    from mistabra.ontology.assess import SupportOut
    ok = {"hypothesis": "h1", "observation": "o1", "reasoning": "because", "value": 0.4}
    assert SupportOut.model_validate({"together": [], "alone": [ok]}).alone[0].value == 0.4
    for bad in ({"value": 1.2}, {"reasoning": ""}, {"value": None}):
        with pytest.raises(ValidationError):
            SupportOut.model_validate({"together": [], "alone": [{**ok, **bad}]})


def test_only_the_most_recent_earlier_observations_are_shown():
    core, seen = answering(lambda d, ids: full(d))
    core.settings.max_earlier = 1
    assess_support(core.gw, journal().state, ("O3",))
    assert [o["text"] for o in seen[0]["earlier_observations"]] == ["text of O2"]


def test_the_reasoning_names_observations_as_the_journal_does():
    def fn(d, ids):
        out = full(d)
        for x in out["alone"]:
            x["reasoning"] = f"{ids['text of O3']} with {ids['text of O1']} rules out {ids['the door was left open']}, not o77"
        return out
    core, _ = answering(fn)
    assert assess_support(core.gw, journal().state, ("O3",)).signals[0].reasoning == "O3 with O1 rules out H1, not o77"


# ---------------------------------------------------------------- the check itself
@functools.lru_cache
def answer_keys():
    import yaml
    from testbed.scenario import discover
    data = yaml.safe_load((check.HERE / "data" / "support_pairs.yaml").read_text(encoding="utf-8"))
    val = {(p[s], p["hypothesis"]): v for p in data["pairs"] for s, v in (("for", .8), ("against", -.9))}
    known = [(g["parts"], g["hypothesis"], g["sign"]) for g in data["groups"]]
    for sc in discover(include_private=False):
        if sc.id.startswith("conj_") and sc.final["refuted"]:
            t = {s.episode.id: s.episode.text for s in sc.steps}
            known.append(([t[i] for i in sc.final["refuting"]], sc.operational.hypotheses[0].claim, -1))
    return val, known


def ideal(d, ids):
    """Answers from the answer keys: what a perfect model would say."""
    val, known = answer_keys()
    out = full(d, 0)
    text = {v: k for k, v in ids.items()}
    for x in out["alone"]:
        x["value"] = val.get((text[x["observation"]], text[x["hypothesis"]]), 0)
    out["together"] = [{"hypothesis": ids[h], "observations": [ids[p] for p in parts], "reasoning": "together", "value": v}
                       for parts, h, v in known if h in ids and all(p in ids for p in parts)]
    return out


def test_a_perfect_model_passes_every_gate_within_the_planned_calls():
    core, _ = answering(ideal)
    m = check.measure(core, log=lambda *_: None)
    assert m["complete"] and all(m["gates"].values()) and m["calls"] <= 130
    assert m["together"]["at_once"]["found"] == 6 and all(g["ok"] for g in m["groups"])
    assert "not passed" not in check.markdown(m, "x")


@pytest.mark.parametrize("gate, spoil", [
    ("opposites", lambda x: x.update(value=abs(x["value"]))), ("strangers", lambda x: x.update(value=x["value"] or 0.4))])
def test_a_model_that_ignores_signs_or_sees_links_everywhere_does_not_pass(gate, spoil):
    def fn(d, ids):
        out = ideal(d, ids)
        for x in out["alone"]:
            spoil(x)
        return out
    core, _ = answering(fn)
    m = check.measure(core, log=lambda *_: None)
    assert not m["gates"][gate] and m["gates"]["together"]


def test_a_model_that_refutes_everything_fails_on_the_controls():
    core, _ = answering(lambda d, ids: full(d, -0.8))
    m = check.measure(core, log=lambda *_: None)
    assert m["together"]["arriving"]["found"] == 6 and not m["gates"]["together"]


def test_the_checks_material_is_new():
    """Neither the testbed's scenarios nor the prompt may contain it, or the check would measure memory."""
    import yaml
    from mistabra.ontology.assess import SUPPORT
    from testbed.scenario import discover
    data = yaml.safe_load((check.HERE / "data" / "support_pairs.yaml").read_text(encoding="utf-8"))
    elsewhere = (SUPPORT.instructions + " ".join(s.episode.text for sc in discover(include_private=False) for s in sc.steps)).lower()
    assert len(data["pairs"]) == 24 and len({p["field"] for p in data["pairs"]}) == 24
    for x in data["pairs"] + data["groups"]:
        assert x["hypothesis"].lower() not in elsewhere
