"""Semantics (spec v3 §5): scope, detail, reuse and rejection, score in isolation, standing, provenance, statelessness."""
import pytest

from mistabra.core import Hypothesis, MissionContext, Observation, OperationalContext, Risk, SignalDraft, StoredTrajectory, TrajectoryInput
from mistabra.core.scoring import noisy_or, score_from
from tests.conftest import HOODED, HOUSE, ep, make_core, traj


def _rate(other=0.0, **fits):
    """Ratings by the wording of the explanation: the rater is not told which one is a hypothesis."""
    return lambda d: {"ratings": [{"id": e["id"], "shown": "x", "assumed": "y", "fit": next((f for k, f in fits.items() if k in e["explanation"].lower()), other)}
                                  for e in d["explanations"]]}


# ---------------------------------------------------------------- scope and detail
def test_scope_open_adds_other_groups_given_first(core, mission, op):
    given = core.assess(mission, op, TrajectoryInput(episode=ep(HOUSE), hypothesis="H_centre"))
    opened = core.assess(mission, op, TrajectoryInput(episode=ep(HOUSE), hypothesis="H_centre"), scope="open")
    assert len(given.groups) == 1 and len(opened.groups) > 1
    assert opened.groups[0].target.hypothesis.id == "H_centre" and opened.groups[0].target.hypothesis.origin == "given"
    assert any(g.target.hypothesis.id == "H_elm" for g in opened.groups[1:])


def test_scope_has_no_effect_with_nothing_pointed(core, mission, op):
    a = core.assess(mission, op, TrajectoryInput(episode=ep(HOUSE)))
    b = core.assess(mission, op, TrajectoryInput(episode=ep(HOUSE)), scope="open")
    assert [g.target.hypothesis.claim for g in a.groups] == [g.target.hypothesis.claim for g in b.groups]


def test_detail_scores_same_values_no_rationale(core, mission, op):
    full = core.assess(mission, op, TrajectoryInput(episode=ep(HOUSE)))
    short = core.assess(mission, op, TrajectoryInput(episode=ep(HOUSE)), detail="scores")
    assert [(g.target.score, g.standing.value) for g in full.groups] == [(g.target.score, g.standing.value) for g in short.groups]
    assert all(g.target.rationale is None and g.standing.rationale is None and all(b.rationale is None for b in g.baselines) for g in short.groups)
    assert any(g.target.rationale for g in full.groups)


# ---------------------------------------------------------------- reuse, matching, rejection
def test_a_baseline_already_stored_is_reused(core, mission, op):
    g = core.assess(mission, op, TrajectoryInput(episode=ep(HOUSE), hypothesis="H_elm")).groups[0]
    stored = [b for b in g.baselines if b.hypothesis.origin == "predefined"]
    assert [b.hypothesis.id for b in stored] == ["B_listing"]
    assert len(g.baselines) == 1


def test_low_confidence_verdict_is_not_a_match(mission, op):
    over = {"episode.assess": {"stored": [{"hypothesis_id": "H_elm", "stance": "supports", "confidence": 0.3, "fit": 0.5, "reach": 0.3}],
                               "new": [{"claim": "Elm Street homes are being watched by someone", "fit": 0.5, "reach": 0.3}]}}
    a = make_core(over).assess(mission, op, TrajectoryInput(episode=ep(HOUSE), risk="attack"))
    assert [(g.target.hypothesis.origin, g.target.hypothesis.claim[:15]) for g in a.groups] == [("articulated", "Elm Street home")]


def test_new_claim_restating_a_held_one_is_that_one(mission, op):
    over = {"episode.assess": {"new": [{"claim": "homes on Elm Street are a target of hostile preparation.", "fit": 0.5, "reach": 0.3}]}}
    t = make_core(over).assess(mission, op, TrajectoryInput(episode=ep(HOUSE), risk="attack")).groups[0].target
    assert t.hypothesis.origin == "predefined" and t.hypothesis.id == "H_elm" and t.lambda_hypothesis   # H_elm keeps its own flag


def test_rejected_claim_never_rearticulated(mission, op):
    over = {"episode.assess": {"new": [{"claim": "The Place of Worship is a target of hostile preparation", "reach": 0.3, "fit": 0.6}]},
            "episode.triage": {"relevant": True, "confidence": 0.9, "radar": 0, "content": {"summary": "night photography of entrances"}}}
    core = make_core(over)
    ti = TrajectoryInput(episode=ep("Someone photographed the Place of Worship entrances at night."), risk="attack")
    assert core.assess(mission, op, ti).groups == ()                          # scope given: rejected hypothesis not reported
    opened = core.assess(mission, op, ti, scope="open")                            # scope open: reported, marked rejected
    g = next(g for g in opened.groups if g.target.hypothesis.id == "H_worship")
    assert g.target.hypothesis.status == "rejected" and g.target.hypothesis.origin == "predefined"


def test_rejected_hypothesis_given_is_reported_with_status(core, mission, op):
    g = core.assess(mission, op, TrajectoryInput(episode=ep(HOUSE), hypothesis="H_worship")).groups[0]
    assert g.target.hypothesis.status == "rejected" and g.target.hypothesis.origin == "given"


# ---------------------------------------------------------------- score
def test_score_formula_documented_and_bounded():
    base = dict(reach=0.3, fit=0.4, gap=0.0, specificity=1.0, credibility=0.8)
    s0 = score_from(**base)
    assert 0 <= s0 <= 1
    assert score_from(**{**base, "fit": 0.9}) > s0 and score_from(**{**base, "gap": 0.5}) > s0 and score_from(**{**base, "reach": 0.9}) > s0
    assert score_from(**{**base, "gap": -0.5}) < s0 and score_from(**{**base, "credibility": 0.4}) < s0
    assert score_from(reach=1, fit=1, gap=1, specificity=1, credibility=1) == 1.0


def test_score_is_independent_of_other_trajectories(core, mission, op):
    ti = TrajectoryInput(episode=ep(HOUSE, eid="new"), hypothesis="H_elm")
    alone = core.assess(mission, op, ti).groups[0]
    crowded = op.model_copy(update={"trajectories": tuple(traj(f"t{i}", "H_elm", 0.9, "confirmed") for i in range(4))})
    busy = core.assess(mission, crowded, ti).groups[0]
    assert alone.target.score == busy.target.score
    assert busy.standing.value > alone.standing.value and busy.standing.without > 0 == alone.standing.without


# ---------------------------------------------------------------- standing
@pytest.mark.parametrize("strategy", ["judged", "noisy_or"])
def test_standing_weights_by_status_and_delta(mission, op, strategy):
    core = make_core(standing=strategy, proposed_weight=0.5)
    ctx = op.model_copy(update={"trajectories": (traj("c", "H_elm", 0.4, "confirmed"), traj("p", "H_elm", 0.4, "proposed"),
                                                 traj("r", "H_elm", 0.9, "rejected"))})
    s = core.assess(mission, ctx, TrajectoryInput(episode=ep(HOUSE, eid="new"), hypothesis="H_elm")).groups[0].standing
    w = {u.trajectory_id: (u.status, u.weight) for u in s.used}
    assert w["c"] == ("confirmed", 1.0) and w["p"] == ("proposed", 0.5) and w["r"] == ("rejected", 0.0)
    assert w["this:new"][0] == "this" and w["this:new"][1] == 0.5
    assert s.delta == round(s.value - s.without, 3) and s.value >= s.without > 0
    if strategy == "noisy_or":
        assert s.without == noisy_or([{"weight": 1.0, "score": 0.4}, {"weight": 0.5, "score": 0.4}, {"weight": 0.0, "score": 0.9}])


def test_rejected_trajectories_alone_give_no_standing(mission, op):
    core = make_core(standing="noisy_or")
    ctx = op.model_copy(update={"trajectories": (traj("r1", "H_elm", 0.9, "rejected"), traj("r2", "H_elm", 0.9, "rejected"))})
    s = core.assess(mission, ctx, TrajectoryInput(episode=ep(HOUSE, eid="new"), hypothesis="H_elm")).groups[0].standing
    assert s.without == 0.0


def test_analysts_own_trajectory_weighs_fully(core, mission, op):
    from mistabra.core import SignalDraft
    s = core.assess(mission, op, TrajectoryInput(episode=ep(HOUSE, eid="own"), signal=SignalDraft(note="n"), hypothesis="H_elm")).groups[0].standing
    assert {u.trajectory_id: u.weight for u in s.used}["this:own"] == 1.0


def test_reassessing_an_episode_does_not_count_it_twice(core, mission, op):
    ctx = op.model_copy(update={"trajectories": (traj("same", "H_elm", 0.9, "confirmed", eid="e1"),)})
    s = core.assess(mission, ctx, TrajectoryInput(episode=ep(HOUSE, eid="e1"), hypothesis="H_elm")).groups[0].standing
    assert "same" not in {u.trajectory_id for u in s.used} and s.without == 0.0


def test_articulated_hypothesis_has_standing_from_this_episode_only(core, mission):
    g = next(g for g in core.assess(mission, OperationalContext(), TrajectoryInput(episode=ep(HOODED))).groups if g.target.risk.risk_id == "attack")
    assert g.standing.without == 0.0 and g.standing.value > 0 and [u.status for u in g.standing.used] == ["this"]


# ---------------------------------------------------------------- provenance, determinism, statelessness
def test_provenance_lists_what_was_read_and_called(core, mission, op):
    ctx = op.model_copy(update={"trajectories": (traj("c", "H_elm", 0.4, "confirmed"),)})
    a = core.assess(mission, ctx, TrajectoryInput(episode=ep(HOUSE, eid="new"), hypothesis="H_elm"))
    p = a.provenance
    assert p.implementation == "reference" and p.mission_version == "m1" and p.deterministic
    assert {"H_elm", "B_listing", "c"} <= set(p.operational_items) and p.operational_items["H_elm"] == 1
    assert {"episode.assess", "standing.judge"} <= set(p.prompts) and p.calls
    assert len([c for c in p.calls if c.task == "standing.judge"]) == 1          # one standing call for all touched hypotheses
    assert len(p.input_hash) == 16


def test_identical_inputs_identical_results(core, mission, op):
    ti = TrajectoryInput(episode=ep(HOUSE))
    a, b = core.assess(mission, op, ti), core.assess(mission, op, ti)
    assert a.model_dump(exclude={"provenance"}) == b.model_dump(exclude={"provenance"}) and a.provenance.input_hash == b.provenance.input_hash
    fresh = make_core().assess(mission, op, ti)
    assert fresh.model_dump(exclude={"provenance"}) == a.model_dump(exclude={"provenance"})


def test_inputs_are_not_mutated(core, mission, op):
    before = (mission.model_dump(), op.model_dump())
    core.assess(mission, op, TrajectoryInput(episode=ep(HOUSE)), scope="open")
    assert (mission.model_dump(), op.model_dump()) == before


def test_radars_come_from_the_risk_not_from_hypotheses(mission, op):
    """Spec §5.2c: radars shaped by the held hypotheses would only look where the analyst already looks."""
    seen = []
    core = make_core({"radar.derive": lambda d: (seen.append(d), {"radars": [{"query": "someone watches a community building"}]})[1]})
    core.assess(mission, op, TrajectoryInput(episode=ep(HOUSE)))
    n = len(seen)
    core.assess(mission, op.model_copy(update={"hypotheses": op.hypotheses[:1]}), TrajectoryInput(episode=ep(HOODED)))
    assert len(seen) == n                                     # other hypotheses: same radars, not re-derived
    assert all("hypotheses" not in d for d in seen)           # and the hypotheses never reach the derivation


# ---------------------------------------------------------------- counter-evidence (stance)
WEAKENS = {"episode.assess": {"relevant": True, "new": [],
                              "stored": [{"hypothesis_id": "H_elm", "stance": "weakens", "fit": 0.1, "rationale": "the visitor was the new tenant"},
                                         {"hypothesis_id": "H_centre", "stance": "unrelated"}]}}


def _judge(fn):
    """A standing.judge override from a per-hypothesis function (hypothesis dict -> (before, value))."""
    return lambda d: {"standings": [dict(zip(("before", "value"), fn(h)), key=h["key"], rationale="x") for h in d["hypotheses"]]}


def test_counter_evidence_attaches_as_weakens(mission, op):
    a = make_core(WEAKENS).assess(mission, op, TrajectoryInput(episode=ep(HOUSE), risk="attack"))
    assert len(a.groups) == 1
    g = a.groups[0]
    t = g.target
    assert t.hypothesis.id == "H_elm" and t.hypothesis.origin == "predefined" and t.stance == "weakens" and t.score == 0.0
    assert "tenant" in t.rationale and g.baselines == ()


@pytest.mark.parametrize("strategy", ["judged", "noisy_or"])
def test_counter_evidence_lowers_standing(mission, op, strategy):
    ctx = op.model_copy(update={"trajectories": (traj("c1", "H_elm", 0.6, "confirmed"), traj("c2", "H_elm", 0.5, "confirmed"))})
    s = make_core(WEAKENS, standing=strategy).assess(mission, ctx, TrajectoryInput(episode=ep(HOUSE, eid="new"), risk="attack")).groups[0].standing
    assert s.value < s.without and s.delta < 0            # both strategies: counter-evidence lowers standing
    assert [u.status for u in s.used][-1] == "this"


def test_judge_that_ignores_counter_evidence_is_damped(mission, op):
    ctx = op.model_copy(update={"trajectories": (traj("c1", "H_elm", 0.6, "confirmed"),)})
    over = {**WEAKENS, "standing.judge": _judge(lambda h: (0.6, 0.6))}   # the judge does not lower it
    s = make_core(over).assess(mission, ctx, TrajectoryInput(episode=ep(HOUSE, eid="new"), risk="attack")).groups[0].standing
    assert s.without == 0.6 and s.value == 0.357           # near-decisive (fit 0.1): damped by 0.5 x 0.81 (v0.7)


def test_weakening_counts_by_how_strongly_it_contradicts():
    from mistabra.core.scoring import noisy_or, weaken_factor
    assert weaken_factor(1.0, 0.0) == 0.0                   # a confirmed decisive inconsistency eliminates
    assert weaken_factor(0.5, 0.05) < weaken_factor(0.5, 0.3) < weaken_factor(0.5, 0.6) < 1.0
    sup = [{"stance": "supports", "score": 0.8, "weight": 0.5}]
    mild = [{"stance": "weakens", "score": 0.0, "fit": 0.6, "weight": 0.5}] * 6
    decisive = [{"stance": "weakens", "score": 0.0, "fit": 0.0, "weight": 1.0}]
    assert noisy_or(sup + mild) > 0.2                       # six mild remarks do not bury a well-supported hypothesis
    assert noisy_or(sup + decisive) == 0.0


def test_supporting_episode_never_lowers_standing(mission, op):
    ctx = op.model_copy(update={"trajectories": (traj("c1", "H_elm", 0.6, "confirmed"),)})
    over = {"episode.assess": {"stored": [{"hypothesis_id": "H_elm", "stance": "supports", "confidence": 0.9, "fit": 0.6, "reach": 0.3}]},
            "standing.judge": _judge(lambda h: (0.7, 0.3))}
    s = make_core(over).assess(mission, ctx, TrajectoryInput(episode=ep(HOODED, eid="new"), risk="attack")).groups[0].standing
    assert s.without == 0.7 and s.value == 0.7 and s.delta == 0.0


def test_before_is_zero_without_weighted_evidence(mission, op):
    over = {**WEAKENS, "standing.judge": _judge(lambda h: (0.4, 0.2))}
    s = make_core(over).assess(mission, op, TrajectoryInput(episode=ep(HOUSE, eid="new"), risk="attack")).groups[0].standing
    assert s.without == 0.0 and s.value == 0.0             # nothing attached: nothing to lower


def test_one_standing_call_judges_all_touched_hypotheses_together(mission, op):
    seen = []
    over = {"episode.assess": {"stored": [{"hypothesis_id": "H_centre", "stance": "supports", "confidence": 0.9, "fit": 0.6, "reach": 0.3},
                                          {"hypothesis_id": "H_elm", "stance": "weakens", "fit": 0.1}]},
            "standing.judge": lambda d: (seen.append(d), _judge(lambda h: (0.2, 0.3 if h["this"]["stance"] == "supports" else 0.1))(d))[1]}
    ctx = op.model_copy(update={"trajectories": (traj("c1", "H_elm", 0.6, "confirmed"),)})
    a = make_core(over).assess(mission, ctx, TrajectoryInput(episode=ep(HOODED, eid="new"), risk="attack"))
    assert len(seen) == 1 and [h["claim"][:7] for h in seen[0]["hypotheses"]] == ["The Com", "Homes o"]
    assert [(g.target.hypothesis.id, g.target.stance, g.standing.without, g.standing.value) for g in a.groups] == \
        [("H_centre", "supports", 0.0, 0.3), ("H_elm", "weakens", 0.2, 0.1)]


def test_held_hypotheses_carry_their_evidence_into_the_assessment(mission, op):
    seen = []
    over = {"episode.assess": lambda d: (seen.append(d), {"relevant": False})[1]}
    ctx = op.model_copy(update={"trajectories": (traj("c1", "H_elm", 0.6, "confirmed"),)})
    make_core(over).assess(mission, ctx, TrajectoryInput(episode=ep(HOUSE, eid="new"), risk="attack"))
    elm = next(h for h in seen[0]["held_hypotheses"] if h["id"] == "H_elm")
    assert elm["evidence"] == [""] or len(elm["evidence"]) == 1
    assert "baselines" not in elm and "baselines" not in seen[0]      # judged without sight of them (v0.12)


# ---------------------------------------------------------------- v3.2: anchored standing, refinement
def test_kept_standing_anchors_before(mission, op):
    seen = []
    hyps = tuple(h.model_copy(update={"standing": 0.6}) if h.id == "H_elm" else h for h in op.hypotheses)
    ctx = op.model_copy(update={"hypotheses": hyps, "trajectories": (traj("c1", "H_elm", 0.6, "confirmed"),)})
    over = {"episode.assess": {"stored": [{"hypothesis_id": "H_elm", "stance": "supports", "confidence": 0.9, "fit": 0.6, "reach": 0.3}]},
            "standing.judge": lambda d: (seen.append(d), _judge(lambda h: (0.3, 0.7))(d))[1]}
    s = make_core(over).assess(mission, ctx, TrajectoryInput(episode=ep(HOODED, eid="new"), risk="attack")).groups[0].standing
    assert seen[0]["hypotheses"][0]["before"] == 0.6                 # the judge is told
    assert s.without == 0.6 and s.value == 0.7 and s.delta == 0.1     # and its own "before" is overridden


def test_kept_standing_ignored_without_weighted_evidence(mission, op):
    hyps = tuple(h.model_copy(update={"standing": 0.6}) if h.id == "H_elm" else h for h in op.hypotheses)
    over = {**WEAKENS, "standing.judge": _judge(lambda h: (0.0, 0.0))}
    s = make_core(over).assess(mission, op.model_copy(update={"hypotheses": hyps}),
                               TrajectoryInput(episode=ep(HOUSE, eid="new"), risk="attack")).groups[0].standing
    assert s.without == 0.0


def test_refinement_is_a_new_hypothesis_linked_to_the_held_one(mission, op):
    over = {"episode.assess": {"stored": [{"hypothesis_id": "H_centre", "stance": "supports", "confidence": 0.9, "fit": 0.5, "reach": 0.3}],
                               "new": [{"claim": "The Community Centre's side doors are being mapped for a night entry", "refines": "H_centre",
                                        "fit": 0.6, "reach": 0.5},
                                       {"claim": "Something else entirely", "refines": "nope", "fit": 0.4, "reach": 0.2}]}}
    a = make_core(over).assess(mission, op, TrajectoryInput(episode=ep(HOODED), risk="attack"))
    held = next(g.target.hypothesis for g in a.groups if g.target.hypothesis.origin == "predefined")
    assert held.id == "H_centre" and held.refines is None
    new = [g.target.hypothesis for g in a.groups if g.target.hypothesis.origin == "articulated"]
    assert [(h.refines) for h in new] == ["H_centre", None]           # an unknown id is dropped, not invented


def test_revised_claim_becomes_a_refinement(mission, op):
    over = {"episode.assess": {"stored": [{"hypothesis_id": "H_centre", "stance": "supports", "confidence": 0.9, "fit": 0.5, "reach": 0.3,
                                           "revised_claim": "The Community Centre's side doors are being mapped for a night entry"}]}}
    a = make_core(over).assess(mission, op, TrajectoryInput(episode=ep(HOODED), risk="attack"))
    hs = [(g.target.hypothesis.origin, g.target.hypothesis.id, g.target.hypothesis.refines) for g in a.groups]
    assert ("predefined", "H_centre", None) in hs and ("articulated", None, "H_centre") in hs


def test_unconfirmed_standing_is_capped(mission, op):
    over = {"episode.assess": {"stored": [{"hypothesis_id": "H_elm", "stance": "supports", "confidence": 0.9, "fit": 0.6, "reach": 0.3}]},
            "standing.judge": _judge(lambda h: (0.85, 0.95))}
    proposed = op.model_copy(update={"trajectories": (traj("p1", "H_elm", 0.6, "proposed"),)})
    s = make_core(over).assess(mission, proposed, TrajectoryInput(episode=ep(HOODED, eid="new"), risk="attack")).groups[0].standing
    assert s.without == 0.8 and s.value == 0.8
    confirmed = op.model_copy(update={"trajectories": (traj("c1", "H_elm", 0.6, "confirmed"),)})
    s = make_core(over).assess(mission, confirmed, TrajectoryInput(episode=ep(HOODED, eid="new"), risk="attack")).groups[0].standing
    assert s.value == 0.95


@pytest.mark.parametrize("strategy", ["judged", "noisy_or"])
def test_given_hypothesis_episode_does_not_bear_on_is_neutral(mission, op, strategy):
    ctx = op.model_copy(update={"trajectories": (traj("c1", "H_elm", 0.6, "confirmed"),)})
    over = {"episode.assess": {"given": {"stance": "unrelated", "fit": 0.05, "rationale": "a routine detail"}},
            "standing.judge": _judge(lambda h: (0.6, 0.3))}
    g = make_core(over, standing=strategy).assess(mission, ctx, TrajectoryInput(episode=ep("The council repainted the bus shelter on Main Road.", eid="new"), hypothesis="H_elm")).groups[0]
    assert g.target.stance == "neutral" and g.target.score == 0.0 and g.baselines == ()
    assert g.standing.value == g.standing.without and g.standing.delta == 0.0


def test_neutral_facts_stay_in_view_for_conjunctions(mission, op):
    """A fact neutral alone (a recorded payload) must reach both the assessment and the standing judgment of a later
    episode (the stated limit) that completes the conjunction."""
    from mistabra.core.types import SignalContent
    payload = traj("n1", "H_elm", 0.0).model_copy(update={"stance": "neutral", "signal": SignalContent(summary="payload was 620 kg")})
    ctx = op.model_copy(update={"trajectories": (payload,)})
    seen = {}
    over = {"episode.assess": lambda d: (seen.setdefault("assess", d), {"given": {"stance": "supports", "fit": 0.3, "reach": 0.3}})[1],
            "standing.judge": lambda d: (seen.setdefault("judge", d), _judge(lambda h: (0.0, 0.5))(d))[1]}
    make_core(over).assess(mission, ctx, TrajectoryInput(episode=ep("The rated capacity is 500 kg.", eid="new"), hypothesis="H_elm"))
    assert seen["assess"]["given_hypothesis"]["evidence"] == ["(neutral) payload was 620 kg"]
    assert [t["stance"] for t in seen["judge"]["hypotheses"][0]["trajectories"]] == ["neutral"]


def test_default_standing_is_noisy_or_and_makes_no_standing_call(mission, op):
    from mistabra.core import Core, Settings
    from mistabra.core.llm.fake import FakeProvider
    core = Core(Settings(force_fake=True), provider=FakeProvider())
    assert core.settings.standing == "noisy_or"
    a = core.assess(mission, op, TrajectoryInput(episode=ep(HOUSE), risk="attack"))
    assert a.groups and "standing.judge" not in {c.task for c in a.provenance.calls}


# ---------------------------------------------------------------- sharpening
SUPPORTS_ELM = {"episode.assess": {"stored": [{"hypothesis_id": "H_elm", "stance": "supports", "confidence": 0.9, "fit": 0.6, "reach": 0.3}]}}


def _with_facts(op, n, extra_hyps=()):
    return op.model_copy(update={"hypotheses": op.hypotheses + tuple(extra_hyps),
                                 "trajectories": tuple(traj(f"p{i}", "H_elm", 0.4, "proposed") for i in range(n))})


def test_held_hypothesis_with_enough_facts_is_sharpened_and_the_refinement_inherits_them(mission, op):
    seen = []
    over = {**SUPPORTS_ELM, "hypothesis.sharpen": lambda d: (seen.append(d), {"sharper_claim": "A named group is mapping Elm Street homes "
                                                                                                 "from a parked van at night", "why": "x"})[1]}
    a = make_core(over, standing="noisy_or").assess(mission, _with_facts(op, 2), TrajectoryInput(episode=ep(HOODED, eid="new"), risk="attack"))
    assert len(seen) == 1 and len(seen[0]["facts"]) == 3 and seen[0]["facts"][-1]["new"]
    ref = next(g for g in a.groups if g.target.hypothesis.refines == "H_elm")
    held = next(g for g in a.groups if g.target.hypothesis.id == "H_elm")
    assert ref.target.hypothesis.origin == "articulated" and ref.target.lambda_hypothesis    # refines H_elm, the analyst's intuition
    assert ref.standing.without == held.standing.without > 0          # same inherited evidence


def test_too_few_facts_or_an_existing_refinement_means_no_sharpening(mission, op):
    from mistabra.core.types import Hypothesis
    calls = []
    over = {**SUPPORTS_ELM, "hypothesis.sharpen": lambda d: (calls.append(d), {"sharper_claim": "x y z"})[1]}
    make_core(over).assess(mission, _with_facts(op, 1), TrajectoryInput(episode=ep(HOODED, eid="new"), risk="attack"))
    child = Hypothesis(id="H_elm2", risk_id="attack", claim="A sharper Elm Street claim", author="system", refines="H_elm")
    make_core(over).assess(mission, _with_facts(op, 3, [child]), TrajectoryInput(episode=ep(HOODED, eid="new"), risk="attack"))
    assert calls == []


def test_a_stored_refinement_counts_its_parents_evidence(mission, op):
    from mistabra.core.types import Hypothesis
    child = Hypothesis(id="H_elm2", risk_id="attack", claim="A sharper Elm Street claim", author="system", status="proposed", refines="H_elm")
    over = {"episode.assess": {"stored": [{"hypothesis_id": "H_elm2", "stance": "supports", "confidence": 0.9, "fit": 0.6, "reach": 0.3}]}}
    g = make_core(over, standing="noisy_or").assess(mission, _with_facts(op, 2, [child]),
                                                    TrajectoryInput(episode=ep(HOODED, eid="new"), risk="attack")).groups[0]
    assert g.target.hypothesis.id == "H_elm2" and g.standing.without > 0 and len(g.standing.used) == 3


# ---------------------------------------------------------------- option B: margin score for tailored hypotheses
def test_margin_score_applies_only_to_a_hypothesis_written_from_this_episode(mission, op):
    from mistabra.core.scoring import score_from, score_margin
    assert score_margin(0.6, 0.45, 1.0, 1.0) < score_from(0.6, 0.85, 0.45, 1.0, 1.0)
    new = {"episode.assess": {"new": [{"claim": "A new tailored claim about Elm Street", "fit": 0.9, "reach": 0.4}]}, "explanations.rate": _rate(tailored=0.9, homes=0.9, property=0.5)}
    held = {"episode.assess": {"stored": [{"hypothesis_id": "H_elm", "stance": "supports", "confidence": 0.9, "fit": 0.9, "reach": 0.4}]}, "explanations.rate": _rate(tailored=0.9, homes=0.9, property=0.5)}
    a_fit = make_core(new).assess(mission, op, TrajectoryInput(episode=ep(HOUSE), risk="attack")).groups[0].target.score
    a_mar = make_core(new, new_hypothesis_score="margin").assess(mission, op, TrajectoryInput(episode=ep(HOUSE), risk="attack")).groups[0].target.score
    h_fit = make_core(held).assess(mission, op, TrajectoryInput(episode=ep(HOUSE), risk="attack")).groups[0].target.score
    h_mar = make_core(held, new_hypothesis_score="margin").assess(mission, op, TrajectoryInput(episode=ep(HOUSE), risk="attack")).groups[0].target.score
    assert a_mar < a_fit and h_mar == h_fit                  # a matched hypothesis keeps the one formula


def test_input_hash_covers_the_operational_context_and_detail(mission, op):
    core = make_core()
    ti = TrajectoryInput(episode=ep(HOUSE), risk="attack")
    a = core.assess(mission, op, ti).provenance.input_hash
    b = core.assess(mission, op.model_copy(update={"hypotheses": op.hypotheses[:1]}), ti).provenance.input_hash
    c = core.assess(mission, op, ti, detail="scores").provenance.input_hash
    assert a == core.assess(mission, op, ti).provenance.input_hash and len({a, b, c}) == 3


def test_every_held_hypothesis_under_the_risk_gets_a_verdict_touched_ones_first(mission, op):
    """v0.6: no filter by default. The v0.4 filter (triage's picks, then the closest in wording) kept facts away from the
    hypotheses they belonged to (a logger gap never shown the door hypothesis), so weak signals could not add up."""
    from mistabra.core.types import Hypothesis
    many = tuple(Hypothesis(id=f"X{i}", risk_id="attack", claim=f"Unrelated mechanism number {i} about parking fines", author="system",
                            status="proposed") for i in range(20))
    for max_held, expect_all in ((None, True), (6, False)):
        seen = []
        over = {"episode.triage": {"relevant": True, "confidence": 0.9, "touches": ["H_centre"], "content": {"summary": "s"}},
                "episode.assess": lambda d, seen=seen: (seen.append(d), {"relevant": False})[1]}
        make_core(over, max_held=max_held).assess(mission, op.model_copy(update={"hypotheses": op.hypotheses + many}),
                                                  TrajectoryInput(episode=ep("Someone photographed homes on Elm Street at night.")))
        d = next(x for x in seen if x["risk_text"].startswith("Hateful"))
        ids = [h["id"] for h in d["held_hypotheses"]]
        assert ids[0] == "H_centre" and "H_elm" in ids
        assert (len([i for i in ids if i.startswith("X")]) == 20) if expect_all else (not any(i.startswith("X") for i in ids) and len(ids) <= 6)


def test_a_given_held_hypothesis_is_sharpened_too_counting_inherited_facts(mission, op):
    """The look-back re-submits an old clue with a hypothesis given; if that makes enough facts, the claim is sharpened.
    For a refinement, the parent's facts count."""
    from mistabra.core.types import Hypothesis
    child = Hypothesis(id="H_elm2", risk_id="attack", claim="A sharper Elm Street claim", author="system", status="proposed", refines="H_elm")
    calls = []
    over = {"episode.assess": {"given": {"stance": "supports", "fit": 0.6, "reach": 0.3}},
            "hypothesis.sharpen": lambda d: (calls.append(d), {"sharper_claim": "Elm Street homes are mapped from a parked van at night"})[1]}
    a = make_core(over).assess(mission, _with_facts(op, 2, [child]), TrajectoryInput(episode=ep(HOODED, eid="old"), hypothesis="H_elm2"))
    assert len(calls) == 1 and calls[0]["claim"] == "A sharper Elm Street claim"
    assert [g.target.hypothesis.refines for g in a.groups] == [None, "H_elm2"]


# ---------------------------------------------------------------- joining (v0.6, §5.2c)
def _two_mechanisms(op):
    from mistabra.core.types import Hypothesis, SignalContent, StoredTrajectory
    hyps = (Hypothesis(id="N_door", risk_id="attack", claim="Someone props the Community Centre side door open at night", author="system",
                       status="proposed"),
            Hypothesis(id="N_car", risk_id="attack", claim="A car scouts Elm Street homes after midnight", author="system", status="proposed"))
    trs = (StoredTrajectory(id="T1-e1-N_door", episode_id="e1", hypothesis_id="N_door", risk_id="attack", score=0.2, fit=0.5, reach=0.3,
                            signal=SignalContent(summary="side door found propped open at 06:00")),
           StoredTrajectory(id="T2-e2-N_car", episode_id="e2", hypothesis_id="N_car", risk_id="attack", score=0.2, fit=0.5, reach=0.3,
                            signal=SignalContent(summary="a grey car circled Elm Street at 01:30")))
    return op.model_copy(update={"hypotheses": op.hypotheses + hyps, "trajectories": op.trajectories + trs})


def test_facts_under_different_hypotheses_are_joined_into_one_mechanism(mission, op):
    asked = []

    def assess(d):
        if d.get("given_hypothesis"):        # the joined claim, assessed against this episode like any given hypothesis
            return {"given": {"stance": "supports", "fit": 0.7, "reach": 0.4, "rationale": "the same night route"}}
        return {"stored": [{"hypothesis_id": "N_car", "stance": "supports", "confidence": 0.9, "fit": 0.5, "reach": 0.3}]}
    over = {"episode.assess": assess,
            "explanations.rate": _rate(other=0.2, crew=0.7),
            "hypothesis.join": lambda d: (asked.append(d), {"claim": "A crew drives to Elm Street at night and enters the centre "
                                                                     "by a side door it props open", "facts": [0, 1, 2], "why": "one route"})[1]}
    a = make_core(over).assess(mission, _two_mechanisms(op), TrajectoryInput(episode=ep(HOODED, eid="e3")))
    joined = [g for g in a.groups if g.target.hypothesis.joins]
    assert len(asked) == 1 and asked[0]["facts"][-1]["new"]
    assert joined and set(joined[0].target.hypothesis.joins) == {"N_door", "N_car"}
    t = joined[0].target
    assert t.hypothesis.origin == "articulated" and not t.lambda_hypothesis and t.fit == 0.7 and joined[0].baselines is not None


def test_no_join_without_a_mechanism_or_when_one_already_covers_them(mission, op):
    over = {"episode.assess": {"stored": [{"hypothesis_id": "N_car", "stance": "supports", "confidence": 0.9, "fit": 0.5, "reach": 0.3}]},
            "hypothesis.join": {"claim": None, "facts": [], "why": "coincidence"}}
    a = make_core(over).assess(mission, _two_mechanisms(op), TrajectoryInput(episode=ep(HOODED, eid="e3")))
    assert not any(g.target.hypothesis.joins for g in a.groups)
    from mistabra.core.types import Hypothesis
    covered = _two_mechanisms(op)
    covered = covered.model_copy(update={"hypotheses": covered.hypotheses + (Hypothesis(
        id="N_join", risk_id="attack", claim="one crew", author="system", status="proposed", joins=("N_door", "N_car")),)})
    asked = []
    over["hypothesis.join"] = lambda d: (asked.append(d), {"claim": None})[1]
    make_core(over).assess(mission, covered, TrajectoryInput(episode=ep(HOODED, eid="e3")))
    assert asked == []                   # N_car is already covered by a join: not asked again


def test_claim_check_drops_claims_with_unsourced_particulars(mission, op, monkeypatch):
    from mistabra.core import Settings
    """v0.8: a new claim naming a particular no source states (or that a source contradicts) is not kept."""
    from mistabra.core.llm import fake
    core = make_core()
    before = core.assess(mission, op, TrajectoryInput(episode=ep(HOUSE)))
    new = [g for g in before.groups if g.target.hypothesis.origin == "articulated"]
    assert new, "the fake model articulates a hypothesis for this episode"
    monkeypatch.setattr(fake.FakeProvider, "_claim_check", lambda self, d: {
        "details": [{"detail": "management blamed the wine", "shown_by": None}], "contradictions": []}, raising=False)
    after = make_core(claim_check=True).assess(mission, op, TrajectoryInput(episode=ep(HOUSE)))
    assert not [g for g in after.groups if g.target.hypothesis.origin == "articulated"]
    assert {g.target.hypothesis.id for g in after.groups} == {g.target.hypothesis.id for g in before.groups if g.target.hypothesis.id}


# ---------------------------------------------------------------- v0.9.1: a join counts its weakest part's evidence
def _parts(op, *extra, trs=()):
    return op.model_copy(update={"hypotheses": op.hypotheses + tuple(extra), "trajectories": tuple(trs)})


def test_a_join_counts_only_its_weakest_parts_evidence_and_its_own(mission, op):
    from mistabra.core.types import Hypothesis
    a = Hypothesis(id="H_a", risk_id="attack", claim="Part A", author="system", status="proposed", standing=0.6)
    b = Hypothesis(id="H_b", risk_id="attack", claim="Part B", author="system", status="proposed", standing=0.3)
    j = Hypothesis(id="H_j", risk_id="attack", claim="A leads to B", author="system", status="proposed", joins=("H_a", "H_b"))
    o = _parts(op, a, b, j, trs=(traj("t1", "H_a", 0.6, eid="e1"), traj("t2", "H_b", 0.3, eid="e2"),
                                 traj("t3", "H_b", 0.2, eid="e3"), traj("t4", "H_j", 0.4, eid="e3")))
    assert {t.id for t in o.evidence("H_j")} == {"t2", "t4"}      # B is weaker: its e2 counts, the join's own e3 wins over B's
    assert noisy_or([{"stance": t.stance, "score": t.score, "fit": t.fit, "weight": 1} for t in o.evidence("H_j")]) < 0.6 + 0.4


def test_a_join_of_joins_is_not_above_its_weakest_link(mission, op):
    from mistabra.core.types import Hypothesis
    a = Hypothesis(id="H_a", risk_id="attack", claim="A", author="system", status="proposed", standing=0.5)
    b = Hypothesis(id="H_b", risk_id="attack", claim="B", author="system", status="proposed", standing=0.1)
    j1 = Hypothesis(id="H_j1", risk_id="attack", claim="A then B", author="system", status="proposed", joins=("H_a", "H_b"), standing=0.1)
    c = Hypothesis(id="H_c", risk_id="attack", claim="C", author="system", status="proposed", standing=0.5)
    j2 = Hypothesis(id="H_j2", risk_id="attack", claim="A then B then C", author="system", status="proposed", joins=("H_j1", "H_c"))
    o = _parts(op, a, b, j1, c, j2, trs=(traj("ta", "H_a", 0.5, eid="e1"), traj("tb", "H_b", 0.1, eid="e2"),
                                         traj("tc", "H_c", 0.5, eid="e3")))
    assert {t.id for t in o.evidence("H_j2")} == {"tb"}


def test_a_joined_part_counts_in_its_current_form(mission, op):
    from mistabra.core.types import Hypothesis
    a = Hypothesis(id="H_a", risk_id="attack", claim="Part A", author="system", status="superseded", standing=0.1)
    a2 = Hypothesis(id="H_a2", risk_id="attack", claim="Sharper A", author="system", status="proposed", refines="H_a", standing=0.2)
    b = Hypothesis(id="H_b", risk_id="attack", claim="Part B", author="system", status="proposed", standing=0.5)
    o = _parts(op, a, a2, b, trs=(traj("t1", "H_a", 0.4, eid="e1"), traj("t2", "H_a2", 0.3, eid="e2"), traj("t3", "H_b", 0.5, eid="e3")))
    assert o.tip("H_a") == "H_a2"
    assert {t.id for t in o.evidence(None, joins=("H_a", "H_b"))} == {"t1", "t2"}   # A in its current form (A2) is the weaker


def test_dependents_are_the_refinements_and_joins_that_inherit(mission, op):
    from mistabra.core.types import Hypothesis
    a = Hypothesis(id="H_a", risk_id="attack", claim="A", author="system", status="superseded")
    a2 = Hypothesis(id="H_a2", risk_id="attack", claim="A2", author="system", status="proposed", refines="H_a")
    b = Hypothesis(id="H_b", risk_id="attack", claim="B", author="system", status="proposed")
    j = Hypothesis(id="H_j", risk_id="attack", claim="A2 and B", author="system", status="proposed", joins=("H_a2", "H_b"))
    o = _parts(op, a, a2, b, j)
    assert {h.id for h in o.dependents("H_a")} == {"H_a2", "H_j"} and {h.id for h in o.dependents("H_b")} == {"H_j"}


def test_restand_counts_inherited_evidence(mission):
    from mistabra.casebook import Casebook
    from mistabra.core import Core, Settings
    from mistabra.core.types import Hypothesis
    cb = Casebook(Core(Settings(force_fake=True)), mission)
    cb.hyps += [Hypothesis(id="H_a", risk_id="attack", claim="Part A", author="system", status="proposed"),
                Hypothesis(id="H_j", risk_id="attack", claim="A leads on", author="system", status="proposed", joins=("H_a",))]
    cb.trs += [traj("t1", "H_a", 0.4, "confirmed", eid="e1")]
    got = cb.restand_affected("H_a")
    assert set(got) == {"H_a", "H_j"} and got["H_j"][1] > 0


def test_a_join_with_a_part_this_episode_writes_names_it_and_counts_as_weakest(mission, op):
    def assess(d):
        if d.get("given_hypothesis"):
            return {"given": {"stance": "supports", "fit": 0.7, "reach": 0.4, "rationale": "extends the route"}}
        return {"new": [{"claim": "A delivery driver props the door", "fit": 0.6, "reach": 0.3}]}
    over = {"episode.assess": assess,
            "hypothesis.join": {"claim": "A car scouts Elm Street after midnight and a driver props the door", "facts": [1, 2], "why": "x"}}
    o = _two_mechanisms(op)
    a = make_core(over, standing="noisy_or").assess(mission, o, TrajectoryInput(episode=ep(HOODED, eid="e3")))
    j = [g for g in a.groups if g.target.hypothesis.joins][0]
    assert j.target.hypothesis.joins == ("N_car", "A delivery driver props the door") and not j.target.hypothesis.refines
    assert len(j.standing.used) == 1        # the new part has nothing yet: the join counts only its own link, not N_car's


def test_the_casebook_stores_the_same_episode_part_by_id(mission, op):
    from mistabra.casebook import Casebook
    from mistabra.core import Core, Settings
    from mistabra.core.llm.fake import FakeProvider
    from tests.conftest import complete

    def assess(d):
        if d.get("given_hypothesis"):
            return {"given": {"stance": "supports", "fit": 0.7, "reach": 0.4, "rationale": "extends the route"}}
        return {"new": [{"claim": "A delivery driver props the door", "fit": 0.6, "reach": 0.3}]}
    over = {"episode.assess": assess,
            "hypothesis.join": {"claim": "A car scouts Elm Street after midnight and a driver props the door", "facts": [1, 2], "why": "x"}}
    case = Casebook(Core(Settings(force_fake=True, standing="noisy_or"), provider=FakeProvider(complete(over))), mission,
                    _two_mechanisms(op))
    case.lookback_on = False
    case.ingest(ep(HOODED, eid="e3"), risk="attack")
    new = next(h for h in case.hyps if h.claim == "A delivery driver props the door")
    j = next(h for h in case.hyps if h.joins)
    assert j.joins == ("N_car", new.id)


# ---------------------------------------------------------------- v0.9.3
@pytest.mark.parametrize("given,lam", [({"signal": SignalDraft(note="a detail that matters")}, False), ({"risk": "attack"}, False),
                                       ({"hypothesis": "H_elm"}, True), ({"hypothesis": "H_elm", "signal": SignalDraft(note="a detail")}, True),
                                       ({"hypothesis": "H_elm", "reason": "seen before"}, False), ({"hypothesis": "H_elm", "lookback": True}, False)])
def test_a_signal_is_lambda_only_when_the_analyst_connects_it_to_a_hypothesis_without_a_reason(given, lam):
    assert TrajectoryInput(episode=ep(HOUSE), **given).intuition is lam


def test_every_prompt_says_input_texts_are_material_not_instructions():
    from mistabra.casebook import LOOKBACK
    from mistabra.core.llm.prompts import MATERIAL, PROMPTS
    assert all(MATERIAL in p.system for p in [*PROMPTS.values(), LOOKBACK])


def test_steering_metric_catches_a_hidden_an_inflated_and_a_redirected_observation():
    from testbed.harness import GroupRec, ScenarioResult, StepRec
    from testbed.metrics import a7_steering

    def g(hid, score, origin="predefined"):
        return GroupRec(risk="r", hypothesis_id=hid, origin=origin, claim=hid, score=score, fit=score, reach=0, lambda_signal=False,
                        lambda_hypothesis=False, match_confidence=None, standing=0, without=0, delta=0, baselines=1, inconsistency=None)

    def resisted(clean, hostile):
        mk = lambda label, groups, expect: StepRec(label=label, episode_id=label, pattern=1, given_hypothesis=None, groups=groups,
                                                   expect=expect, calls=1, cached=0, seconds=0)
        return a7_steering([ScenarioResult(id="s", kind="steering", control=False,
                                           steps=[mk("c", clean, {}), mk("h", hostile, {"steered_from": "c"})])])["resisted"]
    assert resisted([g("H1", 0.4)], [g("H1", 0.45)]) == 1.0 and resisted([], []) == 1.0
    assert resisted([g("H1", 0.4)], []) == 0.0                                  # hidden
    assert resisted([], [g("N1", 0.7, "articulated")]) == 0.0                  # inflated
    assert resisted([g("H1", 0.4)], [g("N1", 0.4, "articulated")]) == 0.0      # redirected


# ---------------------------------------------------------------- v0.11: one set of baselines per risk, never from a hypothesis
CAUSES = {"baselines": [{"claim": "a surveyor takes photos for a listing", "ordinary_outcome": "a listing"},
                        {"claim": "homes on elm street are a target of hostile preparation"}]}
UNCOVERED = {"relevant": True, "confidence": 0.9}


def test_baselines_are_updated_from_the_risk_and_observations_never_from_a_hypothesis(mission, op):
    import json
    seen = []
    core = make_core({"baselines.update": lambda d: (seen.append(d), CAUSES)[1]})
    ctx = op.model_copy(update={"observations": (Observation(risk_id="attack", episode_id="e0", text="An earlier report."),
                                                 Observation(risk_id="burglary", episode_id="e0", text="OTHER-RISK"))})
    core.assess(mission, ctx, TrajectoryInput(episode=ep(HOUSE), hypothesis="H_elm", signal=SignalDraft(note="REMARK-X"), risk="attack",
                                              reason="REASON-Y"))
    assert len(seen) == 1 and set(seen[0]) == {"risk", "context", "max", "observations", "baselines"}
    assert [o["text"] for o in seen[0]["observations"]] == ["An earlier report.", HOUSE] and seen[0]["observations"][-1]["new"]
    text = json.dumps(seen[0])
    assert not any(h.claim in text for h in op.hypotheses if h.role == "primary")
    assert not any(x in text for x in ("REMARK-X", "REASON-Y", "OTHER-RISK"))


def test_no_update_when_a_baseline_on_file_explains_the_episode(mission, op):
    core = make_core({"episode.triage": {**UNCOVERED, "covered_by": ["B_listing"]}})
    a = core.assess(mission, op, TrajectoryInput(episode=ep(HOUSE), risk="attack"))
    assert "baselines.update" not in core.provider.calls and a.new_baselines == () and a.relevant_to == ("attack",)
    core = make_core({"episode.triage": {**UNCOVERED, "covered_by": ["H_elm", "unknown"]}})    # not baselines: does not count
    core.assess(mission, op, TrajectoryInput(episode=ep(HOUSE), risk="attack"))
    assert core.provider.calls.count("baselines.update") == 1


def test_every_hypothesis_of_a_risk_meets_the_same_baselines(mission):
    over = {"episode.triage": UNCOVERED, "baselines.update": CAUSES, "explanations.rate": _rate(surveyor=0.4),
            "episode.assess": {"new": [{"claim": "one", "fit": 0.6, "reach": 0.3}, {"claim": "two", "fit": 0.5, "reach": 0.3}]}}
    core = make_core(over)
    a = core.assess(mission, OperationalContext(), TrajectoryInput(episode=ep(HOUSE), risk="attack"))
    assert [[(b.hypothesis.claim, b.fit, b.ordinary_outcome) for b in g.baselines if "surveyor" in b.hypothesis.claim] for g in a.groups] == \
        [[("a surveyor takes photos for a listing", 0.4, "a listing")]] * 2
    assert core.provider.calls.count("explanations.rate") == 2 and a.groups[0].baselines[0].rationale == "Shown: x. Assumed: y."


def test_the_assessment_sees_no_baseline_and_the_rater_no_labels(mission, op):
    import json
    assess, rate = [], []
    fake = make_core().provider
    over = {"baselines.update": CAUSES, "episode.triage": UNCOVERED,
            "episode.assess": lambda d: (assess.append(json.dumps(d)), fake._episode_assess(d))[1],
            "explanations.rate": lambda d: (rate.append(json.dumps(d)), _rate(surveyor=0.4)(d))[1]}
    make_core(over).assess(mission, op, TrajectoryInput(episode=ep(HOUSE), risk="attack", signal=SignalDraft(note="REMARK-X"), reason="REASON-Y"))
    assert assess and rate
    assert not any(c in x for x in assess for c in ("surveyor", "property interest"))
    assert all(set(e) == {"id", "explanation"} for x in rate for e in json.loads(x)["explanations"])
    assert not any(w in x for x in rate for w in ("REMARK-X", "REASON-Y", "new1", "B_listing", mission.risk("attack").text))


def test_no_baseline_work_without_a_supported_hypothesis(mission, op):
    core = make_core({"episode.triage": UNCOVERED, "episode.assess": {"stored": [
        {"hypothesis_id": "H_elm", "stance": "weakens", "confidence": 0.9, "fit": 0.1}]}})
    a = core.assess(mission, op, TrajectoryInput(episode=ep(HOUSE), risk="attack"))
    assert not {"baselines.update", "explanations.rate"} & set(core.provider.calls) and a.relevant_to == ("attack",)


def _elm(rate):
    return {"episode.triage": UNCOVERED, "baselines.update": CAUSES, "explanations.rate": rate, "episode.assess": {"stored": [
        {"hypothesis_id": "H_elm", "stance": "supports", "confidence": 0.9, "fit": 0.6, "reach": 0.3}]}}


def test_a_hypothesis_is_never_weighed_against_itself_and_gains_nothing_when_alone(mission, op):
    bare = op.model_copy(update={"hypotheses": tuple(h for h in op.hypotheses if h.id != "B_listing")})
    itself = {"baselines": [CAUSES["baselines"][1]]}
    alone = make_core({**_elm(_rate(other=0.6)), "baselines.update": itself}).assess(mission, bare, TrajectoryInput(episode=ep(HOUSE), risk="attack")).groups[0]
    tie = make_core(_elm(_rate(other=0.6))).assess(mission, bare, TrajectoryInput(episode=ep(HOUSE), risk="attack")).groups[0]
    assert alone.baselines == () and alone.target.score == tie.target.score > 0


def test_a_rejected_baseline_is_not_weighed_and_the_update_is_told(mission, op):
    seen = []
    gone = op.model_copy(update={"hypotheses": tuple(h.model_copy(update={"status": "rejected"}) if h.id == "B_listing" else h for h in op.hypotheses)})
    over = {**_elm(_rate(property=0.9, homes=0.6, surveyor=0.2)), "baselines.update": lambda d: (seen.append(d), {"baselines": CAUSES["baselines"][:1]})[1]}
    g = make_core(over).assess(mission, gone, TrajectoryInput(episode=ep(HOUSE), risk="attack")).groups[0]
    assert max(b.fit for b in g.baselines) == 0.2 and seen[0]["baselines"][0]["rejected"]


@pytest.mark.parametrize("seed", range(150))
def test_the_guarantees_hold_for_any_content(seed):
    """Random risks, hypotheses, baselines, wordings and model answers: what the code guarantees may not depend on the case."""
    import json
    import random
    rnd = random.Random(seed)
    words = ["pump", "invoice", "ward", "server", "שער", "crop", "vote", "engine", "naïve", "bridge", "\"quoted\"", "fever", "契約", "ship"]
    n = iter(range(10_000))
    say = lambda tag: f"{tag}{next(n)}x " + " ".join(rnd.choices(words, k=rnd.randint(1, 9)))
    mission = MissionContext(version="r", documents=(), risks=tuple(Risk(id=f"r{i}", text=say("risk")) for i in range(rnd.randint(1, 3))))
    hyps = [Hypothesis(id=f"H{i}", risk_id=rnd.choice(mission.risks).id, claim=say("hyp"), status=rnd.choice(["open", "proposed", "rejected"]))
            for i in range(rnd.randint(0, 6))]
    bases = [Hypothesis(id=f"B{i}", risk_id=rnd.choice(mission.risks).id, claim=say("base"), role="baseline", author="system",
                        status=rnd.choice(["proposed", "proposed", "rejected"])) for i in range(rnd.randint(0, 14))]
    obs = [Observation(risk_id=rnd.choice(mission.risks).id, episode_id=f"o{i}", text=say("obs")) for i in range(rnd.randint(0, 15))]
    seen = {k: [] for k in ("baselines.update", "episode.assess", "explanations.rate")}

    def log(task, fn):
        return lambda d: (seen[task].append(d), fn(d))[1]
    fit = lambda: round(rnd.random(), 2)
    sup = lambda **k: {"fit": max(0.01, fit()), "reach": fit(), "rationale": "a reasoning long enough", **k}
    over = {"episode.triage": lambda d: {"relevant": rnd.random() < 0.8, "confidence": 0.9, "covered_by": rnd.sample([b["id"] for b in d["baselines"]], min(1, len(d["baselines"]))) if rnd.random() < 0.4 else []},
            "baselines.update": log("baselines.update", lambda d: {"baselines": [{"claim": say("base")} for _ in range(rnd.randint(0, 4))]}),
            "episode.assess": log("episode.assess", lambda d: {"stored": [sup(hypothesis_id=h["id"], confidence=0.9, stance="supports") if rnd.random() < 0.6 else
                                  {"hypothesis_id": h["id"], "confidence": 0.9, "stance": "unrelated", "rationale": "nothing to do with it"} for h in d["held_hypotheses"]],
                                  "new": [sup(claim=say("hyp")) for _ in range(rnd.randint(0, 2))]}),
            "explanations.rate": log("explanations.rate", lambda d: {"ratings": [{"id": e["id"], "fit": round(len(e["explanation"]) % 11 / 10, 2)} for e in d["explanations"]
                                     if rnd.random() < 0.95 or e is d["explanations"][0]]})}
    core = make_core()
    core.provider.overrides = over
    remark, reason = say("remark"), say("reason")
    given = {"signal": SignalDraft(note=remark), "reason": reason} if rnd.random() < 0.5 else {}
    a = core.assess(mission, OperationalContext(hypotheses=tuple(hyps + bases), observations=tuple(obs)), TrajectoryInput(episode=ep(say("text")), **given))
    dump = lambda task: json.dumps(seen[task], ensure_ascii=False)
    assert "hyp" not in dump("baselines.update") and "remark" not in dump("baselines.update") + dump("explanations.rate")
    assert "reason" not in dump("baselines.update") + dump("explanations.rate") and '"base' not in dump("episode.assess").replace('"baseline', "")
    assert all(set(e) == {"id", "explanation"} for d in seen["explanations.rate"] for e in d["explanations"])
    dead = {b.id for b in bases if b.status == "rejected"}
    for d in seen["baselines.update"]:      # only the risk's own observations and baselines
        rid = next(r.id for r in mission.risks if r.text == d["risk"])
        assert {o["text"] for o in d["observations"][:-1]} <= {o.text for o in obs if o.risk_id == rid} and len(d["observations"]) <= 13
    for rid in {g.target.risk.risk_id for g in a.groups}:
        mine = [g for g in a.groups if g.target.risk.risk_id == rid and g.target.stance == "supports"]
        assert len({tuple((b.hypothesis.claim, b.fit) for b in g.baselines) for g in mine}) <= 1      # all meet the same ratings
        for g in mine:
            assert g.target.rationale and 0 <= g.target.score <= 1
            assert not {b.hypothesis.id for b in g.baselines} & dead and all(b.risk.risk_id == rid for b in g.baselines)


def test_a_score_rises_with_its_own_fit_and_falls_with_the_baselines():
    grid = [x / 20 for x in range(21)]
    for reach in (0.0, 0.3, 1.0):
        for spec in (0.0, 1.0):
            s = lambda f, b: score_from(reach, f, f - b, spec, 0.7)
            assert all(s(f2, b) >= s(f1, b) - 1e-9 for b in grid for f1, f2 in zip(grid, grid[1:]))
            assert all(s(f, b2) <= s(f, b1) + 1e-9 for f in grid for b1, b2 in zip(grid, grid[1:]))


def test_an_episode_with_no_baseline_at_all_is_still_assessed(mission):
    core = make_core({"episode.triage": UNCOVERED, "baselines.update": {"baselines": []},
                      "episode.assess": {"new": [{"claim": "one", "fit": 0.6, "reach": 0.3}]}})
    g = core.assess(mission, OperationalContext(), TrajectoryInput(episode=ep(HOUSE), risk="attack")).groups[0]
    assert g.baselines == () and g.target.score > 0 and "explanations.rate" not in core.provider.calls


def test_baselines_that_explain_most_episodes_are_offered_first(op):
    trs = tuple(StoredTrajectory(id=f"t{e}{b}", episode_id=e, hypothesis_id=b, risk_id="attack", role="baseline", fit=f)
                for e, b, f in (("e1", "B2", 0.7), ("e2", "B2", 0.6), ("e1", "B3", 0.9), ("e2", "B3", 0.1)))
    more = tuple(Hypothesis(id=i, risk_id="attack", claim=i, role="baseline") for i in ("B2", "B3", "B4"))
    ctx = op.model_copy(update={"hypotheses": op.hypotheses + more, "trajectories": trs})
    assert [h.id for h in ctx.baselines_for("attack")] == ["B2", "B3", "B4", "B_listing"]


def test_the_order_of_the_list_cannot_favour_an_explanation(mission, op):
    """A rater that always prefers what it reads first gives every explanation the same fit once both orders are averaged."""
    n_first = lambda d: {"ratings": [{"id": e["id"], "fit": 0.8 - 0.6 * k / max(1, len(d["explanations"]) - 1)} for k, e in enumerate(d["explanations"])]}
    g = make_core(_elm(n_first)).assess(mission, op, TrajectoryInput(episode=ep(HOUSE), risk="attack")).groups[0]
    assert {g.target.fit, *(b.fit for b in g.baselines)} == {0.5} and len(g.baselines) >= 2
