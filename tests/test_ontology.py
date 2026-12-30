"""Step 1 of the change plan: what the code itself guarantees, for any content. Random states, no model."""
import json
import random

import pytest

from mistabra.core import Settings
from mistabra.ontology import (ACTIONS, Journal, NotAllowed, Support, Thresholds, apply, State, strength, view)
from mistabra.ontology.combine import effective

T = Thresholds()


def sup(value, *obs, h="H", status="proposed"):
    return Support(observations=obs or ("o",), hypothesis=h, value=value, status=status)


def each(*values, status="proposed"):
    return [sup(v, f"o{i}", status=status) for i, v in enumerate(values)]


ONE = {f"o{i}": 1.0 for i in range(30)} | {"o": 1.0}


def word(rnd):
    return "".join(rnd.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(12))


def random_journal(seed: int, path=None, steps: int = 60) -> Journal:
    """A journal of random but allowed events: every kind of event, in random order, with random texts and values."""
    rnd, j, n = random.Random(seed), Journal(path), 0
    j.add("context_set", by="maya", context={"version": "1", "documents": [{"id": "d", "title": word(rnd), "text": word(rnd)}]})
    for r in ("r1", "r2"):
        j.add("risk_set", by="maya", risk={"id": r, "text": word(rnd)})
    while len(j.events) < steps:
        n += 1
        st, by = j.state, rnd.choice(["mistabra", "maya"])
        obs, hyps = list(st.observations), list(st.hypotheses)
        val = rnd.choice([0, round(rnd.uniform(-1, 1), 2)])
        kind = rnd.choice(["obs", "hyp", "sup", "sup", "sup", "group", "lead", "lead", "conflict", "review", "reword", "indep", "propose", "done",
                           "decline", "thresholds"])
        try:
            if kind == "obs":
                j.add("observation_added", by=by, observation={"id": f"O{n}", "text": word(rnd), "credibility": round(rnd.random(), 2)})
                for r in ("r1", "r2"):
                    j.add("relevance_set", observation=f"O{n}", risk=r, relevant=rnd.random() < 0.7)
            elif kind == "hyp":
                j.add("hypothesis_added", by=by, hypothesis={"id": f"H{n}", "text": word(rnd), "reason": rnd.choice([None, word(rnd)]), "independent": rnd.random() < 0.3})
            elif kind == "thresholds":
                j.add("thresholds_set", by="maya", thresholds={"signal_floor": round(rnd.random() / 2, 2), "baseline_band": round(rnd.random() / 2, 2)})
            elif not hyps:
                continue
            elif kind in ("sup", "group") and obs:
                j.add("support_set", by=by, support={"observations": rnd.sample(obs, 1 if kind == "sup" else min(len(obs), rnd.randint(2, 3))),
                                                     "hypothesis": rnd.choice(hyps), "value": val, "reasoning": word(rnd)})
            elif kind == "lead":
                j.add("leads_to_set", by=by, leads_to={"hypothesis": rnd.choice(hyps), "risk": rnd.choice(["r1", "r2"]), "value": val, "reasoning": word(rnd)})
            elif kind == "conflict":
                j.add("conflict_set", by=by, conflict={"hypothesis": rnd.choice(hyps), "context": word(rnd), "reasoning": word(rnd)})
            elif kind == "review" and st.supports:
                j.add("reviewed", by="maya", what="support", key=rnd.choice(list(st.supports)), status=rnd.choice(["confirmed", "rejected", "proposed"]))
            elif kind == "reword":
                j.add("hypothesis_reworded", by="maya", hypothesis=rnd.choice(hyps), text=word(rnd))
            elif kind == "indep":
                j.add("reached_independently", hypothesis=rnd.choice(hyps))
            elif kind == "propose" and len(hyps) > 2:
                a = rnd.sample(hyps, 3)
                j.add("replacement_proposed", replacement={"new": a[0], "old": a[1:]})
                for o in j.state.unchecked(a[0]):
                    j.add("support_set", support={"observations": [o], "hypothesis": a[0], "value": round(rnd.uniform(-1, 1), 2), "reasoning": word(rnd)})
            elif kind in ("done", "decline") and st.replacements:
                j.add("replacement_done" if kind == "done" else "replacement_declined", by="maya", new=rnd.choice(list(st.replacements)))
        except NotAllowed:
            pass
    return j


SEEDS = range(40)


# ---------------------------------------------------------------- combining signals
def test_the_rule_gives_the_values_in_the_plan():
    assert round(strength(each(.6, .6, .6, .6), ONE, T), 2) == 0.76
    assert round(strength(each(.6, .6, .6, .6, -1), ONE, T), 2) == 0.38
    assert strength(each(.6, .6, .6, .6) + [sup(-1, "o9", status="confirmed")], ONE, T) == 0
    assert round(strength(each(.6, .6, .6, .6, -.3), ONE, T), 2) == 0.73


def test_near_zero_signals_do_not_add_up_and_the_floor_is_a_setting():
    assert strength(each(*[.1] * 10), ONE, T) == 0
    assert round(strength(each(*[.1] * 10), ONE, Thresholds(signal_floor=0)), 2) == 0.40
    assert strength(each(.2), ONE, T) > 0                                   # the floor itself counts


@pytest.mark.parametrize("seed", SEEDS)
def test_order_never_matters_and_every_signal_moves_strength_the_right_way(seed):
    rnd = random.Random(seed)
    cred = {f"o{i}": rnd.random() for i in range(9)}
    s = {x.key: x for x in (sup(round(rnd.uniform(-1, 1), 2), *rnd.sample(sorted(cred), rnd.choice([1, 1, 1, 2, 3])),
                                status=rnd.choice(["proposed", "confirmed", "rejected"])) for _ in range(8))}
    s = list(s.values())
    base = strength(s, cred, T)
    assert 0 <= base <= 1
    for _ in range(5):
        assert strength(rnd.sample(s, len(s)), cred, T) == base
    cred["new"] = rnd.random()
    assert strength(s + [sup(rnd.uniform(.2, 1), "new")], cred, T) >= base
    assert strength(s + [sup(rnd.uniform(-1, -.2), "new")], cred, T) <= base
    assert strength(s + [sup(0, "new")], cred, T) == base
    used = [o for x in effective(s) for o in x.observations]
    assert len(used) == len(set(used)), "an observation counts once"


def test_a_signal_from_a_group_stands_for_its_members_until_it_is_rejected():
    alone = [sup(0, "o1"), sup(0, "o2"), sup(0, "o3")]                       # the Chicago shipment: nothing alone, impossible together
    others = [sup(.6, "o4", status="confirmed")]
    group = sup(-1, "o1", "o2", "o3", status="confirmed")
    assert strength(alone + others, ONE, T) == 0.6
    assert strength(alone + others + [group], ONE, T) == 0
    assert strength(alone + others + [group.model_copy(update={"status": "rejected"})], ONE, T) == 0.6
    members = [sup(.3, "o1"), sup(.3, "o2")]
    assert strength(members + [sup(.7, "o1", "o2")], ONE, T) == strength([sup(.7, "o1", "o2")], ONE, T)


def test_unreviewed_signals_alone_stay_below_the_cap():
    assert strength(each(*[1.0] * 10), ONE, T) == 0.8
    assert strength(each(*[1.0] * 10) + [sup(.9, "o20", status="confirmed")], ONE, T) > 0.8


# ---------------------------------------------------------------- playback
@pytest.mark.parametrize("seed", SEEDS)
def test_any_earlier_state_is_rebuilt_exactly(seed, tmp_path):
    j = random_journal(seed, tmp_path / "j.sqlite")
    seen = [State()]
    for e in j.events:
        seen.append(apply(seen[-1], e))
    for k in range(len(j.events) + 1):
        assert j.at(k) == seen[k]
    assert j.at(len(j.events)) == j.state
    j.close()
    again = Journal(tmp_path / "j.sqlite")
    assert again.state == seen[-1] and again.events == j.events
    assert [again.at(k) for k in (0, 10, 30)] == [seen[k] for k in (0, 10, 30)]
    assert [{h: s.strength(h) for h in s.hypotheses} for s in (again.at(30),)] == [{h: s.strength(h) for h in s.hypotheses} for s in (seen[30],)]
    assert len(again.timeline()) == len(j.events) and all(x["what"] and x["by"] for x in again.timeline())


def test_the_stored_journal_cannot_be_changed(tmp_path):
    import sqlite3
    j = Journal(tmp_path / "j.sqlite")
    j.add("risk_set", by="maya", risk={"id": "r", "text": "Stock spoils."})
    for sql in ("DELETE FROM journal", "UPDATE journal SET by = 'x'"):
        with pytest.raises(sqlite3.DatabaseError):
            j._db.execute(sql)


def test_a_forbidden_event_leaves_no_trace(tmp_path):
    j = Journal(tmp_path / "j.sqlite")
    with pytest.raises(NotAllowed):
        j.add("support_set", support={"observations": ["nope"], "hypothesis": "nope", "value": 1, "reasoning": "x"})
    assert not j.events and not Journal(tmp_path / "j.sqlite").events


# ---------------------------------------------------------------- baselines
@pytest.mark.parametrize("seed", SEEDS)
def test_a_baseline_never_changes_the_strength_of_another_hypothesis(seed):
    j = random_journal(seed)
    st = j.state
    before = {h: st.strength(h) for h in st.hypotheses}
    j.add("hypothesis_added", hypothesis={"id": "B", "text": "an everyday cause", "independent": True})
    j.add("leads_to_set", leads_to={"hypothesis": "B", "risk": "r1", "value": 0, "reasoning": "x"})
    for o in st.observations:
        j.add("support_set", support={"observations": [o], "hypothesis": "B", "value": 1, "reasoning": "x"})
    assert {h: j.state.strength(h) for h in before} == before


@pytest.mark.parametrize("seed", SEEDS)
def test_the_comparison_adds_up(seed):
    st = random_journal(seed).state
    for r in st.risks:
        for h in st.of_kind(r, "working"):
            c = st.compare(h, r)
            per = {b: set(st.side(b, r).accounts_for) for b in st.of_kind(r, "baseline")}
            assert set(c.together) == set().union(*per.values(), set()) == set().union(*(per[b] for b in c.causes), set())
            assert not set(c.only_target) & set(c.together) and set(c.only_target) <= set(c.target.accounts_for)
            assert (c.label == "no baselines yet") == (not per)
            assert len(c.target.accounts_for) <= c.observations


def test_working_or_baseline_is_relative_to_the_risk_and_the_band_is_a_setting():
    j = Journal()
    for r in ("a", "b"):
        j.add("risk_set", by="maya", risk={"id": r, "text": r})
    j.add("hypothesis_added", hypothesis={"id": "H", "text": "the printer is failing"})
    j.add("leads_to_set", leads_to={"hypothesis": "H", "risk": "a", "value": -0.6, "reasoning": "x"})
    j.add("leads_to_set", leads_to={"hypothesis": "H", "risk": "b", "value": 0.15, "reasoning": "x"})
    kinds = lambda: (j.state.kind("H", "a"), j.state.kind("H", "b"))
    assert kinds() == ("working", "baseline")                               # working against the outcome is still working
    j.add("thresholds_set", by="maya", thresholds=Settings(baseline_band=0.1).thresholds())
    assert kinds() == ("working", "working")
    assert j.at(5).kind("H", "b") == "baseline"                             # playback keeps the threshold of its time


def test_the_thresholds_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("MISTABRA_SIGNAL_FLOOR", "0.25")
    monkeypatch.setenv("MISTABRA_BASELINE_BAND", "0")
    t = Settings.from_env().thresholds()
    assert (t.signal_floor, t.baseline_band, t.stands_out_margin) == (0.25, 0.0, 0.2)
    with pytest.raises(ValueError):
        Settings(signal_floor=1.5)


# ---------------------------------------------------------------- who sees what
def marked(change: str = "") -> Journal:
    """Every part of the state carries its own mark, so that a leak can be seen. `change` gives one part other content."""
    m = lambda part: f"MARK_{part}" + ("_other" if part == change else "")
    j = Journal()
    j.add("context_set", by="maya", context={"version": "1", "documents": [{"id": "d", "text": m("context")}]})
    j.add("risk_set", by="maya", risk={"id": "r1", "text": m("risk")})
    for o in ("O1", "O2"):
        j.add("observation_added", observation={"id": o, "text": m("observations") + o, "credibility": 1})
        j.add("relevance_set", observation=o, risk="r1", relevant=True)
    j.add("hypothesis_added", by=m("analyst"), hypothesis={"id": "ID_working", "text": m("working"), "reason": m("analyst")})
    j.add("hypothesis_added", hypothesis={"id": "ID_baseline", "text": m("baselines"), "independent": True})
    for h, v in (("ID_working", .8), ("ID_baseline", 0)):
        j.add("leads_to_set", leads_to={"hypothesis": h, "risk": "r1", "value": v, "reasoning": m("leads_to")})
        j.add("support_set", support={"observations": ["O1"], "hypothesis": h, "value": .6, "reasoning": m("supports")})
        j.add("reviewed", by=m("analyst"), why=m("analyst"), what="support", key=(h, ("O1",)), status="confirmed")
    return j


PARTS = ("context", "risk", "observations", "working", "baselines", "supports", "leads_to", "analyst")


@pytest.mark.parametrize("action", ACTIONS)
def test_an_action_sees_what_it_reads_and_nothing_else(action):
    a, st = ACTIONS[action], marked().state
    given = json.dumps(view(st, action, risk="r1", new=("O2",)).given)
    for part in PARTS:
        assert (f"MARK_{part}" in given) == (part in a.reads), part
    assert not (a.reads & a.must_not_see)
    assert "ID_" not in given and "O1\"" not in given.replace("MARK_observationsO1", ""), "real ids give things away"
    for word_ in ("baseline", "independent", "lambda", "author", "status", "confirmed"):
        assert word_ not in given.replace("MARK_baselines", "")


@pytest.mark.parametrize("action", ACTIONS)
def test_what_an_action_must_not_see_cannot_change_its_input(action):
    a = ACTIONS[action]
    base = view(marked().state, action, risk="r1", new=("O2",)).given
    for part in set(PARTS) - a.reads:
        assert view(marked(part).state, action, risk="r1", new=("O2",)).given == base, part


@pytest.mark.parametrize("seed", SEEDS)
def test_baselines_are_asked_for_with_the_same_words_whatever_the_hypotheses_say(seed):
    j = random_journal(seed)
    ask = lambda: view(j.state, "generate_baselines", risk="r1").given
    before = ask()
    j.add("hypothesis_added", by="maya", hypothesis={"id": "X", "text": "something the analyst believes"})
    j.add("leads_to_set", by="maya", leads_to={"hypothesis": "X", "risk": "r1", "value": 1})
    for o in list(j.state.observations)[:3]:
        j.add("support_set", by="maya", support={"observations": [o], "hypothesis": "X", "value": 1})
    assert ask() == before


def test_the_list_to_assess_has_an_order_that_says_nothing():
    j = marked()
    v, w = (view(j.state, "assess_support", new=("O2",), reverse=r) for r in (False, True))
    assert [h["text"] for h in v.given["hypotheses"]] == [h["text"] for h in w.given["hypotheses"]][::-1]
    assert {v.names[h["id"]] for h in v.given["hypotheses"]} == {"ID_working", "ID_baseline"}


def test_the_order_depends_on_the_wording_alone():
    def texts(items):
        j = Journal()
        j.add("risk_set", by="maya", risk={"id": "r", "text": "x"})
        for hid, text in items:
            j.add("hypothesis_added", hypothesis={"id": hid, "text": text})
        return [h["text"] for h in view(j.state, "assess_support").given["hypotheses"]]
    words = [f"cause number {i}" for i in range(8)]
    first = texts([(f"H{i}", w) for i, w in enumerate(words)])
    assert first != words and sorted(first) == words
    assert texts([(f"B{9 - i}", w) for i, w in enumerate(words)]) == first == texts([(f"H{i}", w) for i, w in enumerate(words[::-1])])


# ---------------------------------------------------------------- rules nobody can switch off
def lab(author="maya", reason=None) -> Journal:
    j = Journal()
    j.add("risk_set", by="maya", risk={"id": "r", "text": "Stock spoils."})
    j.add("observation_added", observation={"id": "O", "text": "The door was ajar.", "credibility": 1})
    j.add("relevance_set", observation="O", risk="r", relevant=True)
    j.add("hypothesis_added", by=author, hypothesis={"id": "H", "text": "The door is left open.", "reason": reason})
    j.add("support_set", support={"observations": ["O"], "hypothesis": "H", "value": .6, "reasoning": "it was ajar"})
    return j


def test_only_a_person_reviews_and_mistabra_does_not_change_it():
    j = lab()
    with pytest.raises(NotAllowed):
        j.add("reviewed", what="support", key=("H", ("O",)), status="confirmed")
    j.add("reviewed", by="maya", what="support", key=("H", ("O",)), status="rejected")
    with pytest.raises(NotAllowed):
        j.add("support_set", support={"observations": ["O"], "hypothesis": "H", "value": .9, "reasoning": "again"})
    assert j.state.strength("H") == 0


def test_lambda_marks_an_analysts_intuition_only():
    assert lab().state.hypotheses["H"].is_lambda and not lab(reason="I saw it").state.hypotheses["H"].is_lambda
    j = lab("mistabra")
    assert not j.state.hypotheses["H"].is_lambda and not j.state.supports["H", ("O",)].is_lambda
    j.add("support_set", by="maya", support={"observations": ["O"], "hypothesis": "H", "value": .5})
    assert j.state.supports["H", ("O",)].is_lambda
    with pytest.raises(NotAllowed):                                        # what Mistabra raises carries its reasoning
        lab().add("support_set", support={"observations": ["O"], "hypothesis": "H", "value": .5})


def test_a_link_an_analyst_made_stays_theirs_when_mistabra_explains_it():
    j = lab("mistabra")
    j.add("support_set", by="maya", support={"observations": ["O"], "hypothesis": "H", "value": .5})
    j.add("support_set", support={"observations": ["O"], "hypothesis": "H", "value": .3, "reasoning": "it was ajar"})
    s = j.state.supports["H", ("O",)]
    assert (s.author, s.is_lambda, s.value, s.reasoning) == ("maya", True, .3, "it was ajar")
    assert [x["by"] for x in j.timeline()][-2:] == ["maya", "mistabra"]


def test_rewording_asks_for_a_new_assessment_and_keeps_what_was_confirmed_in_sight():
    j = lab()
    j.add("leads_to_set", leads_to={"hypothesis": "H", "risk": "r", "value": .8, "reasoning": "x"})
    j.add("reviewed", by="maya", what="support", key=("H", ("O",)), status="confirmed")
    j.add("hypothesis_reworded", by="maya", hypothesis="H", text="The door is left open at night.")
    st = j.state
    assert st.strength("H") == 0 and st.unchecked("H") == ("O",) and [s.value for s in st.earlier_wording] == [.6]
    assert st.kind("H", "r") == "unlinked"                                  # its effect on the risk was also about the old wording
    j.add("support_set", support={"observations": ["O"], "hypothesis": "H", "value": .4, "reasoning": "again"})
    assert j.state.supports["H", ("O",)].status == "proposed" and j.state.unchecked("H") == ()
    with pytest.raises(NotAllowed):
        j.add("hypothesis_reworded", hypothesis="H", text="Mistabra's own words")


def test_a_replacement_needs_a_full_assessment_and_the_analysts_approval():
    j = lab()
    j.add("hypothesis_added", hypothesis={"id": "N", "text": "The door is left open during night deliveries."})
    j.add("replacement_proposed", replacement={"new": "N", "old": ["H"]})
    with pytest.raises(NotAllowed, match="not yet assessed"):
        j.add("replacement_done", by="maya", new="N")
    j.add("support_set", support={"observations": ["O"], "hypothesis": "N", "value": .5, "reasoning": "it was ajar"})
    with pytest.raises(NotAllowed, match="approval"):
        j.add("replacement_done", new="N")
    j.add("replacement_done", by="maya", new="N")
    st = j.state
    assert set(st.hypotheses) == {"N"} and st.hypotheses["N"].is_lambda     # sharpening an intuition: still the analyst's
    assert {s.hypothesis for s in st.supports.values()} == {"N"}
    own = lab("mistabra")
    own.add("hypothesis_added", hypothesis={"id": "N", "text": "The door is left open during night deliveries."})
    own.add("replacement_proposed", replacement={"new": "N", "old": ["H"]})
    own.add("support_set", support={"observations": ["O"], "hypothesis": "N", "value": .5, "reasoning": "x"})
    own.add("replacement_done", new="N")                                    # its own hypothesis: no approval needed
    assert set(own.state.hypotheses) == {"N"}


@pytest.mark.parametrize("seed", SEEDS)
def test_a_hypothesis_disappears_only_when_another_covers_it(seed):
    j = random_journal(seed, steps=120)
    st = State()
    for e in j.events:
        after = apply(st, e)
        for h in set(st.hypotheses) - set(after.hypotheses):
            assert e.kind == "replacement_done" and st.covered(h, e.data["new"])
        st = after


# ---------------------------------------------------------------- the cold store, as in the drawings
def test_the_cold_store_story_plays_back():
    j = Journal()
    j.add("risk_set", by="maya", risk={"id": "spoil", "text": "Vaccine stock spoils."})
    texts = {"door": "Door found ajar on Saturday", "alarm": "Door alarm silenced during a night delivery", "current": "Compressor B drew high current that night",
             "gap": "Temperature gap, then 8.4 °C", "service": "Compressor service postponed", "test": "Compressor B tested: no fault found"}
    say = lambda h, **v: [j.add("support_set", support={"observations": k.split("_"), "hypothesis": h, "value": x, "reasoning": "x"}) for k, x in v.items()]

    def arrives(o):
        j.add("observation_added", observation={"id": o, "text": texts[o], "credibility": 1})
        j.add("relevance_set", observation=o, risk="spoil", relevant=True)

    def raises(h, text, effect, by="mistabra", **kw):
        j.add("hypothesis_added", by=by, hypothesis={"id": h, "text": text, **kw})
        j.add("leads_to_set", leads_to={"hypothesis": h, "risk": "spoil", "value": effect, "reasoning": "x"})
    arrives("door")
    raises("A", "The door is left open during night deliveries", .8, by="maya")
    raises("N", "The cleaner opened the door in the morning", 0, independent=True)
    say("A", door=.6), say("N", door=.5)
    arrives("alarm"); say("A", alarm=.6), say("N", alarm=0)
    arrives("current"); raises("B", "Compressor B is failing", .9); say("A", current=0), say("N", current=0), say("B", door=0, alarm=0, current=.6)
    arrives("gap"); raises("L", "The logger dropped out by itself", 0, independent=True)
    say("A", gap=.4), say("N", gap=0), say("B", gap=.4), say("L", door=0, alarm=0, current=0, gap=.3)
    arrives("service"); say("A", service=0), say("N", service=0), say("B", service=.3), say("L", service=0)
    before = len(j.events)
    raises("C", "The open door lets in warm air, which overloads compressor B", .9)
    j.add("replacement_proposed", replacement={"new": "C", "old": ["A", "B"]})
    say("C", door=.3, alarm=0, current=.2, alarm_current=.7, gap=.5, service=0)
    j.add("replacement_done", by="maya", new="C")
    assert set(j.state.hypotheses) == {"N", "B", "L", "C"}                  # the service supports only B, so B stays
    assert j.timeline()[-1]["what"] == ("replaced “The door is left open during night deliveries” with “The open door lets in warm air, which "
                                        "overloads compressor B”; kept “Compressor B is failing”, which it does not cover")
    arrives("test"); say("C", test=.2), say("B", test=-.7), say("N", test=0), say("L", test=0)
    st = j.state
    assert [round(st.strength(h), 2) for h in "CBNL"] == [0.63, 0.40, 0.25, 0.15]
    c = st.compare("C", "spoil")
    assert (len(c.target.accounts_for), c.observations, c.best_baseline.hypothesis, len(c.together), len(c.causes)) == (5, 6, "N", 2, 2)
    assert c.only_target == ("alarm", "current", "test") and c.label == "stands out"
    assert set(j.at(before).hypotheses) == {"A", "N", "B", "L"} and round(j.at(before).strength("A"), 2) == 0.61


def test_a_vaguer_larger_group_does_not_push_out_a_decisive_one():
    from mistabra.ontology.combine import effective
    from mistabra.ontology.types import Support
    s = lambda obs, v: Support(hypothesis="H", observations=tuple(obs), value=v, reasoning="r")
    pair, vague = s(["a", "b"], -1), s(["a", "b", "c"], -0.4)
    for order in ([pair, vague], [vague, pair]):
        assert [(x.observations, x.value) for x in effective([*order, s(["c"], 0.3)])] == [(("a", "b"), -1), (("c",), 0.3)]
    same = s(["a", "b", "c"], -1)                 # equally strong: the larger stands for more
    assert effective([pair, same]) == [same]
