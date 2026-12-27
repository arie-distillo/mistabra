"""The Casebook: the layer above the core that keeps a case between calls."""
import json

from mistabra.casebook import Casebook
from mistabra.core import Core, Episode, Settings
from mistabra.core.llm.fake import FakeProvider

from .conftest import HOUSE, complete, ep, make_core


def _case(mission, op=None, path=None, **kw):
    return Casebook(Core(Settings(force_fake=True), provider=FakeProvider(complete(kw.pop("overrides", {})))), mission, op, path=path, **kw)


def test_ingest_keeps_what_the_core_returned(mission):
    case = _case(mission)
    got = case.ingest(ep(HOUSE), risk="attack")
    assert got.assessment.groups and len(got.trajectories) == len(got.assessment.groups)
    assert {t.id for t in case.trajectories()} >= set(got.trajectories)
    assert all(case.hypothesis(h) is not None for h in got.hypothesis_ids) and got.created
    assert case.assessments[-1]["trajectories"] == got.trajectories


def test_the_case_is_the_next_calls_operational_context(mission):
    case = _case(mission)
    first = case.ingest(ep(HOUSE, eid="e1"), risk="attack")
    second = case.ingest(ep(HOUSE, eid="e2"), risk="attack")
    assert second.assessment.groups[0].standing.without > 0            # the first episode's trajectory was weighed
    assert first.hypothesis_ids[0] in {h.id for h in case.hypotheses("attack")}


def test_analyst_decisions_are_recorded_and_change_the_case(mission):
    case = _case(mission)
    hid = case.add_hypothesis("Someone is mapping homes on Elm Street", risk="attack")
    got = case.ingest(ep(HOUSE), risk="attack")
    t = got.trajectories[0]
    case.confirm(t, by="arie", note="seen on camera")
    assert next(x for x in case.trajectories() if x.id == t).status == "confirmed"
    assert case.hypothesis(got.hypothesis_ids[0]).standing is None          # re-judged from the evidence next time
    case.reject_hypothesis(hid, by="arie", note="no link")
    assert case.hypothesis(hid).status == "rejected" and case.hypothesis(hid).version == 2
    d = case.decisions
    assert [(x["kind"], x["status"], x["by"]) for x in d] == [("trajectory", "confirmed", "arie"), ("hypothesis", "rejected", "arie")]
    assert d[0]["assessment"] == case.assessments[-1]["id"] and d[0]["previous"] == "proposed"


def test_export_joins_each_decision_with_its_assessment(mission, tmp_path):
    case = _case(mission)
    got = case.ingest(ep(HOUSE), risk="attack")
    case.confirm(got.trajectories[0], by="arie")
    out = tmp_path / "feedback.jsonl"
    assert case.export(out) == 1
    row = json.loads(out.read_text(encoding="utf-8"))
    assert row["decision"]["status"] == "confirmed" and row["episode"]["text"] == HOUSE
    assert row["assessment"]["groups"] and row["trajectory"]["id"] == got.trajectories[0]


def test_a_casebook_on_disk_survives_a_restart(mission, tmp_path):
    db = tmp_path / "case.sqlite"
    case = _case(mission, path=db)
    hid = case.add_hypothesis("Someone is mapping homes on Elm Street", risk="attack")
    got = case.ingest(ep(HOUSE), risk="attack")
    case.confirm(got.trajectories[0], by="arie")
    again = _case(mission, path=db)
    assert again.hypothesis(hid).claim.startswith("Someone") and len(again.trajectories()) == len(case.trajectories())
    assert again.decisions == case.decisions and again.assessments == case.assessments
    assert again.add_hypothesis("another", risk="attack") != hid                  # counters were restored too


def test_look_back_can_be_turned_off_and_has_a_budget(mission):
    case = _case(mission, lookback=False)
    case.ingest(Episode(id="x1", text="The council repainted the bus shelter on Main Road."))
    got = case.ingest(ep(HOUSE), risk="attack")
    assert got.lookback == [] and case.unattached
    case = _case(mission, lookback_budget=0)
    case.ingest(Episode(id="x1", text="The council repainted the bus shelter on Main Road."))
    assert case.ingest(ep(HOUSE), risk="attack").lookback == []


def test_set_mission_changes_the_mission_and_needs_a_new_version(mission, tmp_path):
    import pytest
    from mistabra.core import Document, MissionContext
    case = Casebook(Core(Settings(force_fake=True)), mission, path=tmp_path / "c.sqlite")
    with pytest.raises(ValueError):
        case.set_mission(mission)
    m2 = MissionContext(version=mission.version + "-2", documents=(*mission.documents, Document(id="d9", text="More background.")),
                        risks=mission.risks)
    case.set_mission(m2)
    assert case.mission.version == m2.version
    reopened = Casebook(Core(Settings(force_fake=True)), m2, path=tmp_path / "c.sqlite")
    assert reopened._state()["mission_version"] == m2.version


def test_read_accessors(mission):
    case = Casebook(Core(Settings(force_fake=True)), mission)
    h = case.add_hypothesis("Someone is mapping the household's routine.", risk=mission.risks[0].id)
    got = case.ingest(ep(HOUSE, "e1"))
    case.ingest(ep("The canteen added a vegetarian option to the lunch menu.", "e2"))
    assert [e.id for e in case.episodes()] == ["e1", "e2"]
    if got.trajectories:
        t = got.trajectories[0]
        assert case.assessment_for(t)["episode"]["id"] == "e1"
        case.confirm(t, by="arie", note="checked")
        assert [d["status"] for d in case.decisions_on(t)] == ["confirmed"]
    assert case.assessment_for("nope") is None
    assert h in {x.id for x in case.hypotheses()}


def test_applications_can_run_their_own_prompts_offline():
    from pydantic import BaseModel
    from mistabra.core.llm.fake import register_fake
    from mistabra.core.llm.prompts import Prompt

    class Echo(BaseModel):
        words: int

    p = Prompt("app.echo", "1", "You count words.", "Count the words. Schema: {\"words\": int}", Echo, "fast")
    register_fake("app.echo", lambda d: {"words": len(d["text"].split())})
    core = Core(Settings(force_fake=True))
    assert core.run_prompt(p, {"text": "three little words"}).words == 3
    assert core.run_prompt(p, {"text": "three little words"}).words == 3          # second call comes from the cache


def test_restand_follows_decisions(mission):
    case = _case(mission)
    got = case.ingest(ep(HOUSE), risk="attack")
    hid, tid = got.hypothesis_ids[0], got.trajectories[0]
    before = case.hypothesis(hid).standing
    case.confirm(tid, by="a", note="seen it myself")
    assert case.hypothesis(hid).standing is None                  # cleared by the decision
    was, now = case.restand(hid)
    assert was is None and now >= before and case.hypothesis(hid).standing == now
    case.reject(tid, by="a", note="wrong house")
    assert case.restand(hid)[1] == 0.0


def test_update_hypothesis_bumps_version_and_is_recorded(mission):
    case = _case(mission)
    hid = case.add_hypothesis("Radicals scout members' homes", risk="attack")
    case.update_hypothesis(hid, "Radicals scout members' homes on Elm Street", by="a", note="narrower")
    h = case.hypothesis(hid)
    assert h.version == 2 and "Elm Street" in h.claim
    d = case.decisions_on(hid)[-1]
    assert d["previous_claim"] == "Radicals scout members' homes" and d["note"] == "narrower"


def test_public_look_back_for_an_analyst_hypothesis(mission):
    case = _case(mission)
    case.ingest(ep("The bakery on Main Street extended its opening hours.", eid="e0"), risk="attack")
    assert len(case.unattached) == 1
    hid = case.add_hypothesis("Someone is photographing members' houses before an attack", risk="attack")
    found, calls = case.look_back(hid)
    assert calls and all(lb.hypothesis_id == hid or case.hypothesis(lb.hypothesis_id).refines == hid for lb in found)
    case.reject_hypothesis(hid, by="a", note="no")
    assert case.look_back(hid) == ([], [])


# ---------------------------------------------------------------- Lambda = the analyst's intuition (v0.5)
def test_an_analysts_hypothesis_is_lambda_unless_it_comes_with_a_reason(mission):
    case = _case(mission)
    hunch = case.add_hypothesis("Someone is mapping homes on Elm Street", risk="attack")
    reasoned = case.add_hypothesis("A burglary crew is casing Elm Street", risk="burglary", reason="two break-ins there last month")
    assert case.hypothesis(hunch).is_lambda and not case.hypothesis(reasoned).is_lambda
    assert case.hypothesis(reasoned).reason == "two break-ins there last month"


def test_mistabras_own_hypotheses_and_links_are_never_lambda_the_analysts_pointing_is(mission):
    case = _case(mission)
    stream = case.ingest(ep(HOUSE, eid="e1"))                                   # nobody pointed it
    assert stream.created and not any(case.hypothesis(h).is_lambda for h in stream.created)
    assert not any(t.lambda_signal for t in case.trajectories() if t.episode_id == "e1")
    case.ingest(ep(HOUSE, eid="e4"), risk="attack")                             # a risk, no hypothesis: Mistabra makes the connection
    assert not any(t.lambda_signal for t in case.trajectories() if t.episode_id == "e4")
    h = case.add_hypothesis("Homes on Elm Street are being watched", risk="attack")
    case.ingest(ep(HOUSE, eid="e2"), hypothesis=h)                              # "this matters for h, I can't say why"
    assert all(t.lambda_signal for t in case.trajectories() if t.episode_id == "e2" and t.role == "primary")
    explained = case.ingest(ep(HOUSE, eid="e3"), hypothesis=h, reason="the same car was seen at the centre")
    assert not any(t.lambda_signal for t in case.trajectories() if t.episode_id == "e3")
    assert not any(t.lambda_signal for t in case.trajectories() if t.role == "baseline")
    assert explained.assessment.groups


def test_casebooks_from_before_v05_are_relabelled_on_open(mission, tmp_path):
    import sqlite3
    path = tmp_path / "old.sqlite"
    case = _case(mission, path=path)
    h = case.add_hypothesis("Someone is mapping homes on Elm Street", risk="attack")
    case.ingest(ep(HOUSE, eid="e1"))
    db = sqlite3.connect(path)          # rewrite it as v0.4 stored it: Lambda = articulated by the layer, no format
    st = {k: json.loads(v) for k, v in db.execute("SELECT key, value FROM casebook").fetchall()}
    for x in st["hypotheses"]:
        x["lambda"] = x["author"] == "system" and x["role"] == "primary"
        x.pop("reason", None)
    st.pop("format", None)
    db.execute("DELETE FROM casebook WHERE key = 'format'")
    db.executemany("UPDATE casebook SET value = ? WHERE key = ?", [(json.dumps(v), k) for k, v in st.items()])
    db.commit()
    db.close()
    again = _case(mission, path=path)
    assert again.hypothesis(h).is_lambda
    assert not any(x.is_lambda for x in again.hypotheses() if x.author == "system")


def test_look_back_offers_episodes_that_already_support_another_hypothesis(mission):
    """v0.6: an episode may support several hypotheses. The analyst's own hypothesis (or a joined one) must be able to
    collect facts already filed under Mistabra's hypotheses, not only the unattached ones."""
    offered = []
    case = _case(mission, overrides={"lookback.select": lambda d: (offered.append([e["text"] for e in d["episodes"]]),
                                                                    {"indices": [], "why": "x"})[1]})
    first = case.ingest(ep(HOUSE, eid="e1"), risk="attack")
    assert first.assessment.groups                                      # e1 now supports some hypothesis
    hid = case.add_hypothesis("Someone is mapping homes on Elm Street", risk="attack")
    case.look_back(hid)
    assert offered and any(HOUSE[:30] in t for t in offered[-1])


def test_a_refinement_supersedes_the_layers_own_hypothesis_not_the_analysts(mission):
    """v0.7: Mistabra's own hypothesis gives way to its sharper version; an analyst's stays held beside it."""
    from mistabra.core.types import HypothesisRef
    case = _case(mission)
    with case._lock:
        n1 = case._hyp_id(HypothesisRef(origin="articulated", claim="A leak near Mill Road"), "attack", "primary")
        n2 = case._hyp_id(HypothesisRef(origin="articulated", claim="The plant's failed backflow preventer", refines=n1), "attack", "primary")
        # the superseded claim, articulated again, lands on its refinement
        again = case._hyp_id(HypothesisRef(origin="articulated", claim="A leak near Mill Road"), "attack", "primary")
    assert case.hypothesis(n1).status == "superseded" and again == n2
    assert n1 not in {h.id for h in case.op.primaries("attack")}
    assert case.decisions[-1]["status"] == "superseded" and case.decisions[-1]["by"] == "mistabra"
    hid = case.add_hypothesis("Someone is mapping homes on Elm Street", risk="attack")
    with case._lock:
        case._hyp_id(HypothesisRef(origin="articulated", claim="A named group maps Elm Street homes", refines=hid), "attack", "primary")
    assert case.hypothesis(hid).status == "open"
    assert [a.id for a in case.op.ancestors(n2)] == [n1]


def test_a_second_refinement_refines_the_current_form_and_supersedes_it(mission):
    from mistabra.core.types import HypothesisRef
    case = Casebook(Core(Settings(force_fake=True)), mission)
    p = case._hyp_id(HypothesisRef(origin="articulated", claim="Parent claim"), "attack", "primary")
    r1 = case._hyp_id(HypothesisRef(origin="articulated", claim="Sharper one", refines=p), "attack", "primary")
    r2 = case._hyp_id(HypothesisRef(origin="articulated", claim="Sharper two", refines=p), "attack", "primary")
    assert case.hypothesis(r2).refines == r1
    assert [h.id for h in case.hypotheses() if h.status not in ("superseded", "rejected")] == [r2]


# ---------------------------------------------------------------- v0.11: one maintained set of baselines per risk
def test_the_baselines_of_a_risk_are_kept_and_updated_only_when_needed(mission, tmp_path):
    case = Casebook(make_core(), mission, path=tmp_path / "c.sqlite", lookback=False)
    calls = case.core.provider.calls
    case.ingest(ep(HOUSE, eid="e1"), risk="attack")
    assert calls.count("baselines.update") == 1 and calls.count("baselines.rate") == 1
    case.ingest(ep(HOUSE + " Again.", eid="e2"), risk="attack")                  # explained by what is on file
    assert calls.count("baselines.update") == 1
    reopened = Casebook(case.core, mission, path=tmp_path / "c.sqlite", lookback=False)
    assert [(o.risk_id, o.episode_id) for o in reopened.observations] == [("attack", "e1"), ("attack", "e2")]
    h = reopened.add_hypothesis("Somebody is mapping homes on Elm Street", risk="attack")
    found, _ = reopened.look_back(h)
    assert found and calls.count("baselines.update") == 1 and calls.count("baselines.rate") == 2    # one per observation, none for the look-back
    assert {b.fit for f in found for b in f.group.baselines} == {t.fit for t in reopened.trs if t.role == "baseline"}
    bs = [x for x in reopened.hyps if x.role == "baseline" and h in x.baseline_of]
    assert bs and all(len(b.baseline_of) >= 2 for b in bs)                       # the same ones compete with both hypotheses
    pairs = [(t.episode_id, t.hypothesis_id) for t in reopened.trs if t.role == "baseline"]
    assert len(pairs) == len(set(pairs))                                         # one trajectory per episode and baseline


def test_an_observation_is_kept_for_the_baselines_even_when_no_hypothesis_is_supported(mission):
    case = Casebook(make_core({"episode.assess": {"relevant": True}}), mission, lookback=False)
    got = case.ingest(ep(HOUSE, eid="e1"), risk="attack")
    assert not got.assessment.groups and [o.episode_id for o in case.observations] == ["e1"]
