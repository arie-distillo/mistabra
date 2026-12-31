"""Refine, join, replace, and look again at observations set aside, with scripted answers."""
import pytest

from mistabra.ontology import Journal, NotAllowed, develop
from mistabra.ontology.develop import candidates, propose, settle, worth_developing
from mistabra.ontology.observe import observe, set_aside, study
from testbed import develop as check
from tests.test_generate import add, assess, core, journal, judge, link, obs, pair, working


def proposing(*proposals):
    """Each proposal: (text, the texts of what it replaces)."""
    def fn(d):
        ids = {h["text"]: h["id"] for h in d["hypotheses"]}
        return {"steps": [], "proposals": [{"reasoning": "o1 leads to o2", "replaces": [ids.get(t, t) for t in old], "text": text} for text, old in proposals]}
    return fn


def says_all(d):
    """Every new statement says all that is required of it, and more."""
    return {"pairs": [pair(n["id"], h, other_alone=True) for n in d["new"] for h in d["required"]]}


def model(proposals=(), support=None, seen=None, again=None, **kw):
    kw.setdefault("same", says_all)
    c = core(seen, link=kw.pop("link", link(lambda h, r: 0.9)), support=assess(support or (lambda o, h: 0.6)), **kw)
    for task, fn in (("hypotheses.develop", proposing(*proposals)), ("observation.again", again or (lambda d: {"matters": []}))):
        def f(d, fn=fn, task=task):
            if seen is not None:
                seen.append((task, d))
            return fn(d)
        c.provider.overrides[task] = f
    return c


def two(by="mistabra"):
    """Two working hypotheses: A is supported by O1 and O2, B by O2 and O3."""
    j = journal()
    for n in (1, 2, 3):
        j.add("observation_added", observation=obs(n))
        j.add("relevance_set", observation=f"O{n}", risk="floods", relevant=True)
    for h, text, mine in (("A", "the drain is blocked", (1, 2)), ("B", "the pump runs all night", (2, 3))):
        add(j, h, text, by=by if h == "A" else "mistabra", leads={"floods": 0.9})
        for n in (1, 2, 3):
            j.add("support_set", support={"observations": [f"O{n}"], "hypothesis": h, "value": 0.6 if n in mine else 0, "reasoning": "because"})
    return j


JOIN = ("the blocked drain keeps the pump running", ["the drain is blocked", "the pump runs all night"])
only = lambda *numbers: lambda o, h: 0.6 if int(o.split()[-1]) in numbers else 0


def test_a_joined_hypothesis_takes_the_place_of_what_it_covers():
    j = two()
    out = develop(j, model([JOIN]).gw, "floods")
    st = j.state
    assert list(out.values()) == ["replaced"] and [h.text for h in st.hypotheses.values()] == [JOIN[0]]
    assert j.at(len(j.events)) == st and len(j.at(len(j.events) - 1).hypotheses) == 3, "what it replaced can be played back"
    assert any("replaced" in x["what"] for x in j.timeline())


def test_an_id_is_never_used_twice():
    j = two()
    develop(j, model([JOIN]).gw, "floods")
    with pytest.raises(NotAllowed, match="audit trail"):
        add(j, "A", "something else")
    first = [h for h in j.state.hypotheses]
    j2 = journal()
    c = model([("one cause behind both", ["the pump fails", "the roof leaks"])], working=working("the pump fails", "the roof leaks"))
    for n in (1, 2, 3):
        observe(j2, c.gw, obs(n))
    ids = [e.data["hypothesis"]["id"] for e in j2.events if e.kind == "hypothesis_added"]
    assert first and len(ids) == len(set(ids)) > len(j2.state.hypotheses)


def test_a_part_the_joined_one_does_not_cover_stays():
    j = two()
    out = develop(j, model([JOIN], support=only(1, 2)).gw, "floods")
    assert list(out.values()) == ["replaced"]
    assert {h.text for h in j.state.hypotheses.values()} == {JOIN[0], "the pump runs all night"}


@pytest.mark.parametrize("kw, why", [({"support": only(1)}, "does not account for"), ({"link": link(lambda h, r: 0)}, "does not affect the risk"),
                                     ({"support": lambda o, h: 0.2 if int(o.split()[-1]) < 3 else -0.9}, "clearly less supported")])
def test_a_proposal_that_turns_out_no_better_is_withdrawn(kw, why):
    j = two()
    before = j.state.hypotheses
    assert list(develop(j, model([JOIN], **kw).gw, "floods").values()) == ["withdrawn"]
    assert j.state.hypotheses == before and not j.state.replacements and why in j.events[-1].why


def test_only_what_the_new_one_says_as_well_is_replaced():
    for alone, left in ((("A",), {"the drain is blocked", JOIN[0]}), (("A", "B"), {"the drain is blocked", "the pump runs all night"})):
        j = two()
        texts = {j.state.hypotheses[h].text for h in alone}

        def fn(d):
            t = {x["id"]: x["text"] for x in d["others"]}
            return {"pairs": [pair("n1", h, t[h] in texts, True) for h in d["required"]]}
        develop(j, model([JOIN], same=fn).gw, "floods")
        assert {h.text for h in j.state.hypotheses.values()} == left
    j = two()
    assert develop(j, model([JOIN], same=lambda d: {"pairs": []}).gw, "floods") == {}, "no answer: nothing is replaced"


def test_a_proposal_that_covers_nothing_costs_one_question():
    j, seen = two(), []
    c = model([JOIN], support=only(1), seen=seen)
    develop(j, c.gw, "floods")
    assert [t for t, _ in seen if t in ("link", "context", "observation.again")] == [] and set(j.state.hypotheses) == {"A", "B"}


def test_an_analysts_hypothesis_waits_for_their_approval():
    for approve in (True, False):
        j = two(by="maya")
        (new,), = [develop(j, model([JOIN]).gw, "floods")]
        assert new in j.state.replacements and set(j.state.hypotheses) == {"A", "B", new}
        assert candidates(j.state, "floods") == (), "nothing more is proposed about them meanwhile"
        with pytest.raises(NotAllowed, match="approval"):
            j.add("replacement_done", new=new)
        j.add("replacement_done" if approve else "replacement_declined", by="maya", new=new)
        assert ("A" in j.state.hypotheses) != approve


def test_an_entry_that_says_it_already_may_take_the_place_of_the_others():
    j = two()
    j.add("support_set", support={"observations": ["O1"], "hypothesis": "B", "value": 0.6, "reasoning": "because"})
    out = develop(j, model([("The pump runs all night.", ["the drain is blocked", "the pump runs all night"])]).gw, "floods")
    assert out == {"B": "replaced"} and set(j.state.hypotheses) == {"B"}
    j = two()          # it does not cover the other one: the proposal goes, the hypothesis stays
    out = develop(j, model([("the pump runs all night", ["the drain is blocked", "the pump runs all night"])]).gw, "floods")
    assert out == {"B": "withdrawn"} and set(j.state.hypotheses) == {"A", "B"}


def test_mistabra_cannot_withdraw_what_a_person_raised():
    j = two(by="maya")
    j.add("replacement_proposed", replacement={"new": "A", "old": ["B"], "reasoning": "because"})
    with pytest.raises(NotAllowed, match="person"):
        j.add("replacement_withdrawn", new="A", drop=True)
    assert settle(j, "A", "floods", fresh=False) == "withdrawn" and "A" in j.state.hypotheses


def test_proposals_see_no_baseline_and_no_author_and_do_not_share_an_entry():
    j, seen = two(by="maya"), []
    add(j, "Z", "EVERYDAY the floor is mopped", leads={"floods": 0})
    got = propose(model([JOIN, ("the drain is full of leaves", ["the drain is blocked"]), ("nothing real", ["h77"]), ("nothing at all", [])], seen=seen).gw, j.state, "floods")
    assert [p.old for p in got] == [("A", "B")] and got[0].why == "O1 leads to O2"
    assert "EVERYDAY" not in str(seen) and "maya" not in str(seen) and "supported_by" in str(seen)


def test_developing_waits_until_there_is_something_to_read_together():
    j = journal()
    c = model(working=working("the pump fails"))
    observe(j, c.gw, obs(1))
    assert not worth_developing(j.state, "floods", "O1")
    observe(j, c.gw, obs(2))
    assert worth_developing(j.state, "floods", "O2")
    assert worth_developing(two().state, "floods", "O2")


def test_a_new_hypothesis_brings_back_an_observation_and_every_hypothesis_meets_it():
    j, seen = journal(), []
    add(j, "B", "the floor is mopped at noon", leads={"floods": 0})
    c = model(seen=seen, triage=judge(False))
    observe(j, c.gw, obs(1))
    observe(j, c.gw, obs(2))
    assert set_aside(j.state) == ("O1", "O2")
    j.add("relevance_set", by="maya", observation="O2", risk="floods", relevant=False)
    both = lambda d: {"matters": [{"observation": o["id"], "hypothesis": h["id"], "reasoning": "o1 is a step of h1"} for o in d["new_observations"] for h in d["hypotheses"]]}
    add(j, "W", "the pump fails")
    study(j, model(seen=seen, again=both).gw, ("W",))
    st = j.state
    assert st.is_relevant("O1") and not st.is_relevant("O2"), "what a person set aside stays there"
    assert st.side("W").accounts_for == st.side("B").accounts_for == ("O1",)
    assert any(e.why == "looked at again because of W: O1 is a step of W" for e in j.events)
    with pytest.raises(NotAllowed, match="judged"):
        j.add("relevance_set", observation="O2", risk="floods", relevant=True)


def test_a_new_baseline_does_not_bring_observations_back():
    j, seen = journal(), []
    c = model(seen=seen, triage=judge(False), link=link(lambda h, r: 0))
    observe(j, c.gw, obs(1))
    add(j, "B", "the floor is mopped at noon")
    study(j, c.gw, ("B",))
    assert not [t for t, _ in seen if t == "observation.again"]


# ---------------------------------------------------------------- the check itself
def scripted(join=True, everything=False, find=True, lax=False):
    import yaml
    cases = {x["risk"]: x for x in yaml.safe_load((check.HERE / "data" / "develop_cases.yaml").read_text(encoding="utf-8"))}
    facts = {s.episode.text for sc in check.discover(include_private=False) for s in sc.steps if s.expect.get("role") == "cluster_member"}

    def dev(d):
        x = cases[d["risk"]["text"]]
        old = [x["hypotheses"][h][0] for h in (x["expect"] or (["A", "B"] if everything else []))]
        return proposing(("one chain of causes", old))(d) if old and (join or everything) else {"steps": [], "proposals": []}
    c = core()
    c.provider.overrides["hypotheses.develop"] = dev
    truth = {(x["a"], x["b"]): x for x in yaml.safe_load((check.HERE / "data" / "compare_pairs.yaml").read_text(encoding="utf-8"))}

    def cmp(d):
        x = truth[d["new"][0]["text"], d["others"][0]["text"]]
        return {"pairs": [pair("n1", "h1", not x["a_says_b"] and not lax, not x["b_says_a"] and not lax)]}
    c.provider.overrides["hypotheses.compare"] = cmp
    c.provider.overrides["observation.again"] = lambda d: {"matters": [
        {"observation": o["id"], "hypothesis": "h1", "reasoning": "because"} for o in d["new_observations"] if find and o["text"] in facts]}
    return c


def test_the_check_passes_a_perfect_model_and_fails_a_spoiled_one():
    m = check.measure(scripted())
    assert all(m["gates"].values()) and not m["failed"] and m["calls"] <= 55 and "as expected" in check.markdown(m, "x")
    for spoiled, gate in (({"join": False}, "joined"), ({"everything": True}, "apart"), ({"find": False}, "found_again"), ({"lax": True}, "compared")):
        assert [k for k, v in check.measure(scripted(**spoiled))["gates"].items() if not v] == [gate]


# ---------------------------------------------------------------- what a person rejected does not come back inside something longer
def rejected(j, h="R", text="the caretaker floods the hall"):
    add(j, h, text, leads={"floods": 0.9})
    j.add("reviewed", by="maya", what="hypothesis", key=(h,), status="rejected")
    return j


LONGER = "the caretaker floods the hall to hide a theft"


def test_what_contains_a_rejected_hypothesis_waits_and_nothing_is_built_on_it():
    j, seen = rejected(journal()), []
    c = model(seen=seen, triage=judge(True), working=working("a man lets water into the hall to hide a theft"))
    (h,) = observe(j, c.gw, obs(1))
    st = j.state
    assert st.hypotheses[h].revives == ("R",) and st.waits(h) and st.strength(h) > 0, "it is assessed, so that the analyst can judge it"
    assert h not in st.of_kind("floods", "working") and not st.trajectories("floods") and not candidates(st, "floods")
    assert any("it waits, because it contains the rejected “the caretaker floods the hall”" in x["what"] for x in j.timeline())
    seen.clear()
    observe(j, model(seen=seen, triage=judge(True), same=lambda d: {"pairs": []}).gw, obs(2))
    shown = {t: d for t, d in seen}
    assert not shown["working"]["hypotheses"] and not shown["triage"]["hypotheses"]
    assert "O2" in j.state.side(h).accounts_for, "what speaks for it stays up to date"


def test_only_a_person_lets_it_in():
    def held():
        j = rejected(journal())
        j.add("hypothesis_added", hypothesis={"id": "M1", "text": LONGER, "revives": ["R"]})
        j.add("leads_to_set", leads_to={"hypothesis": "M1", "risk": "floods", "value": 0.9, "reasoning": "because"})
        return j
    with pytest.raises(NotAllowed, match="only a person"):
        held().add("hypothesis_let_in", hypothesis="M1")
    for kind, data in (("hypothesis_let_in", {"hypothesis": "M1"}), ("reviewed", {"what": "hypothesis", "key": ["M1"], "status": "confirmed"}),
                       ("reviewed", {"what": "hypothesis", "key": ["R"], "status": "proposed"}), ("hypothesis_reworded", {"hypothesis": "M1", "text": "something else"})):
        j = held()
        assert j.state.waits("M1")
        j.add(kind, by="maya", **data)
        assert not j.state.waits("M1") and j.at(len(j.events)) == j.state, kind
    j = held()
    j.add("hypothesis_let_in", by="maya", hypothesis="M1")
    assert j.state.of_kind("floods", "working") == ["M1"]
    with pytest.raises(NotAllowed, match="does not wait"):
        j.add("hypothesis_let_in", by="maya", hypothesis="M1")
    with pytest.raises(NotAllowed, match="only a rejected"):
        j.add("hypothesis_added", hypothesis={"id": "M2", "text": "x and more", "revives": ["M1"]})
    j.add("hypothesis_added", by="maya", hypothesis={"id": "H9", "text": LONGER + " again", "revives": ["R"]})
    assert not j.state.waits("H9"), "a person's own hypothesis never waits"


def test_a_joined_hypothesis_that_contains_a_rejected_one_waits_too():
    j = rejected(two())
    text = "the caretaker floods the hall and the pump runs all night"
    ((h, what),) = develop(j, model([(text, JOIN[1])]).gw, "floods").items()
    assert what == "waiting" and j.state.waits(h) and len(j.state.replacements) == 1 and {"A", "B"} <= set(j.state.hypotheses)
    with pytest.raises(NotAllowed, match="must let it in"):
        j.add("replacement_done", new=h)
    j.add("replacement_done", by="maya", new=h)
    assert not j.state.waits(h) and set(j.state.hypotheses) == {"R", h}


def test_what_a_person_let_in_can_be_refined_without_asking_again():
    j = rejected(two())
    j.add("hypothesis_added", hypothesis={"id": "M1", "text": LONGER, "revives": ["R"]})
    j.add("leads_to_set", leads_to={"hypothesis": "M1", "risk": "floods", "value": 0.9, "reasoning": "because"})
    for n in (1, 2, 3):
        j.add("support_set", support={"observations": [f"O{n}"], "hypothesis": "M1", "value": 0.6, "reasoning": "because"})
    j.add("hypothesis_let_in", by="maya", hypothesis="M1")
    out = develop(j, model([("the caretaker floods the hall at night to hide a theft of chairs", [LONGER])]).gw, "floods")
    assert list(out.values()) == ["replaced"]


def test_a_rejected_hypothesis_is_always_asked_about_and_found_word_for_word():
    from mistabra.ontology.generate import Draft, without_repeats
    j, asked = rejected(journal()), []

    def silent(d):
        asked.append(d["required"])
        return {"pairs": []}
    ds = tuple(Draft(t, "y", False) for t in (LONGER, "the drain is blocked"))
    kept, _ = without_repeats(core(same=silent).gw, j.state, ds)
    assert [d.revives for d in kept] == [("R",), ()] and len(asked[0]) == 1
