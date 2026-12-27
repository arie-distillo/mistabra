"""The reference implementation of `assess` (spec v3 §4–5).

    core = Core(Settings.from_env())
    result = core.assess(mission, operational, TrajectoryInput(episode=..., hypothesis=..., risk=...))

Flow per candidate risk:
  1. episode.triage (fast): is the episode relevant — directly, or through a held hypothesis — and which radar does it
     answer? Gives the signal (given | predefined | articulated). Skipped when the analyst gives the signal; an
     irrelevant episode stops here unless the analyst pointed it at a hypothesis or risk.
  2. episode.assess (reasoning): a verdict on every held hypothesis (supports | weakens | unrelated), and new hypotheses
     only for mechanisms the held ones miss. It does not see the baselines.
  3. When a hypothesis is supported, the baselines it is compared with (§5.3a). baselines.update adds everyday
     explanations when triage found none on file that explains the episode; it sees no hypothesis, signal or remark of
     the analyst's. explanations.rate then rates hypotheses and baselines in one unlabelled list.
  4. standing.judge (reasoning): every hypothesis the episode touched, judged together, before and after this episode.
Then score (formula, the episode alone) and provenance. radar.derive runs once per mission version and risk.

Candidate risks are assessed in parallel; results are combined in a fixed order, so parallelism never changes an
answer.

The layer reads both contexts and writes neither. Its only state is derived: radars per (mission version, risk,
stored claims) and the model-output cache, so identical inputs return identical results.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor

from .llm import Gateway, LLMAuthError, LLMError, Recorder, make_backend
from .llm.prompts import GivenUnrelated
from .scoring import score_margin, noisy_or, score_from, uses, weaken_factor, weight_of
from .settings import Settings
from .types import (AssessedTrajectory, Assessment, AssessmentGroup, Episode, Hypothesis, HypothesisDraft, HypothesisRef,
                    MissionContext, NewBaseline, OperationalContext, Provenance, Risk, RiskRef, SignalContent, SignalOut, Standing,
                    TrajectoryInput)

IMPLEMENTATION = "reference"
VERSION = "0.3.0"
_TOKEN = re.compile(r"\w+")


def _norm(s: str) -> str:
    return " ".join(_TOKEN.findall((s or "").lower()))


def _pmap(fn, items: list) -> list:
    """Map in parallel, results in input order. Exceptions propagate (the first one, after all finish)."""
    items = list(items)
    if len(items) <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=min(len(items), 8)) as ex:
        return list(ex.map(fn, items))


def _clip(x: float) -> float:
    return round(max(0.0, min(1.0, float(x))), 3)


@dataclass
class _Entry:
    """One hypothesis the episode bears on: its reference, the stance, and the model's assessment of it."""
    href: HypothesisRef
    stance: str
    verdict: object
    baselines: tuple = ()          # the risk's baselines as rated for this episode: (HypothesisRef, outcome, rationale, fit)
    fit: float | None = None       # from the same ratings; None (no baseline to compare with): the assessment's own


class _Run:
    """Bookkeeping for one `assess` call: model calls and operational items read."""
    def __init__(self):
        self.rec = Recorder()
        self.read: dict[str, int] = {}
        self.baselines: dict[str, tuple[NewBaseline, ...]] = {}   # risk id -> what this call added to its baselines
        self.relevant: dict[str, bool] = {}
        self.asks = False

    def saw(self, *items):
        for it in items:
            self.read[it.id] = it.version


class Core:
    def __init__(self, settings: Settings | None = None, *, provider=None):
        self.settings = settings or Settings.from_env()
        self.provider = provider or make_backend(self.settings)
        self.gw = Gateway(self.settings, self.provider)
        self._radars: dict[tuple, list[str]] = {}
        self._lock = threading.Lock()

    # ================================================================ public
    def assess(self, mission: MissionContext, operational: OperationalContext, trajectory: TrajectoryInput, *,
               scope: str = "given", detail: str = "full") -> Assessment:
        if scope not in ("given", "open"):
            raise ValueError("scope must be 'given' or 'open'")
        if detail not in ("full", "scores"):
            raise ValueError("detail must be 'full' or 'scores'")
        run = _Run()
        run.rec.label = trajectory.episode.id
        groups = self._groups(mission, operational, trajectory, run, primary=True)
        if scope == "open" and (trajectory.hypothesis is not None or trajectory.risk is not None):
            stripped = TrajectoryInput(episode=trajectory.episode, signal=trajectory.signal)
            seen = {self._key(g) for g in groups}
            for g in self._groups(mission, operational, stripped, run, primary=False, include_rejected=True):
                if self._key(g) not in seen:
                    groups.append(g)
                    seen.add(self._key(g))
        if detail == "scores":
            groups = [self._strip(g) for g in groups]
        prov = Provenance(
            implementation=IMPLEMENTATION, implementation_version=VERSION,
            models=tuple(sorted({c.model for c in run.rec.calls})), prompts={c.task: c.prompt_version for c in run.rec.calls},
            mission_version=mission.version, operational_items=dict(sorted(run.read.items())),
            # the whole input: trajectory, options, mission version and the full operational context (two calls that
            # differ in any hypothesis or piece of evidence get different hashes), plus the settings that shape the output
            input_hash=hashlib.sha256(json.dumps({"t": trajectory.model_dump(mode="json", by_alias=True), "scope": scope, "detail": detail,
                                                  "mission": mission.version, "op": operational.model_dump(mode="json", by_alias=True),
                                                  "config": self._config()}, sort_keys=True).encode()).hexdigest()[:16],
            # replayable, not merely temperature 0: hosted models are not reproducible even at temperature 0, so only an
            # answer built entirely from the cache or the offline fake can be reproduced exactly
            deterministic=self.provider.name == "fake" or all(c.cached for c in run.rec.calls),
            calls=tuple(run.rec.calls))
        return Assessment(groups=tuple(groups), pattern=trajectory.pattern, provenance=prov,
                          new_baselines=tuple(b for rid in sorted(run.baselines) for b in run.baselines[rid]),
                          asks_assessor=run.asks, relevant_to=tuple(sorted(run.relevant)))

    def run_prompt(self, prompt, variables: dict):
        """Run a caller's own versioned prompt (a `mistabra.core.llm.prompts.Prompt`) through the same provider, cache,
        call log and budget as the engine's prompts. Returns the validated output model. With the offline fake model,
        register a fake answer first with `mistabra.core.llm.fake.register_fake(prompt.id, fn)`."""
        return self.gw.call(prompt.id, variables, prompt=prompt)

    def _config(self) -> dict:
        st = self.settings
        return {"provider": self.provider.name, "model": st.model, "fast_model": st.fast_model, "standing": st.standing,
                "temperature": st.temperature, "new_hypothesis_score": st.new_hypothesis_score,
                **{k: getattr(st, k) for k in ("relevance_threshold", "match_threshold", "proposed_weight", "unconfirmed_cap", "max_trajectories",
                                               "max_baselines", "max_offered_baselines", "max_observations", "max_attached", "max_evidence", "sharpen_after")}}

    # ================================================================ groups
    @staticmethod
    def _key(g: AssessmentGroup) -> str:
        h = g.target.hypothesis
        return f"{g.target.risk.risk_id}|{h.id or _norm(h.claim)}"

    def _groups(self, mission: MissionContext, op: OperationalContext, ti: TrajectoryInput, run: _Run, *,
                primary: bool, include_rejected: bool = False) -> list[AssessmentGroup]:
        given_h: Hypothesis | None = None
        given_claim: str | None = None
        if isinstance(ti.hypothesis, str):
            given_h = op.hypothesis(ti.hypothesis)
            if given_h is None:
                raise KeyError(f"hypothesis {ti.hypothesis!r} is not in the operational context")
            run.saw(given_h)
            given_claim = given_h.claim
        elif isinstance(ti.hypothesis, HypothesisDraft):
            given_claim = ti.hypothesis.claim

        inconsistency = None
        if ti.risk is not None:
            r = mission.risk(ti.risk)
            if r is None:
                raise KeyError(f"risk {ti.risk!r} is not in the mission context")
            risks, risk_origin = [r], "given"
            if given_h is not None and given_h.risk_id != r.id:
                inconsistency = f"hypothesis {given_h.id} belongs to risk {given_h.risk_id}, not to the given risk {r.id}"
        elif given_h is not None:
            r = mission.risk(given_h.risk_id)
            if r is None:
                raise KeyError(f"hypothesis {given_h.id} refers to risk {given_h.risk_id!r}, which is not in the mission context")
            risks, risk_origin = [r], "predefined"
        else:
            risks, risk_origin = list(mission.active_risks), "predefined"

        pointed = ti.hypothesis is not None or ti.risk is not None
        candidates = [g for gs in _pmap(lambda risk: self._for_risk(mission, op, ti, risk, risk_origin, given_h, given_claim, pointed,
                                                                     run, include_rejected), risks) for g in gs]

        if given_claim is not None and not given_h and len(risks) > 1 and candidates:
            # a draft hypothesis without a risk: one group, under the risk it fits best
            candidates = [max(candidates, key=lambda g: (g.target.fit * (0.5 + g.target.reach), g.target.score))]
        if inconsistency:
            candidates = [g.model_copy(update={"inconsistency": inconsistency}) for g in candidates]
        given_first = sorted(candidates, key=lambda g: (g.target.hypothesis.origin != "given", -g.target.score))
        return given_first

    # ---------------------------------------------------------------- one risk
    def _for_risk(self, mission, op: OperationalContext, ti: TrajectoryInput, risk: Risk, risk_origin, given_h, given_claim,
                  pointed: bool, run: _Run, include_rejected: bool) -> list[AssessmentGroup]:
        ep = ti.episode
        ctx = self._snippets(mission, ep.text + " " + risk.text, 4)
        known = {h.id: h for h in op.primaries(risk.id, include_rejected=True)}
        held = [h for h in known.values() if given_h is None or h.id != given_h.id]
        retired = {_norm(h.claim) for h in op.hypotheses if h.risk_id == risk.id and h.status == "superseded"}   # v0.7
        run.saw(*held)

        # 1. triage → signal
        touches: list[str] = []
        on_file = op.baselines_for(risk.id)
        covered, matters = False, True
        if ti.signal is not None:
            signal = SignalOut(content=ti.signal.content or SignalContent(summary=ti.signal.note), origin="given")
        else:
            queries = self._radar_queries(mission, op, risk, run)
            tr = self.gw.call("episode.triage", {
                "risk_text": risk.text, "episode": {"text": ep.text, "source": ep.source},
                "radars": [{"index": i, "query": q} for i, q in enumerate(queries)],
                "held_hypotheses": [{"id": h.id, "claim": h.claim, "status": h.status} for h in held],
                "baselines": self._live_baselines(on_file)}, recorder=run.rec)
            touches = list(tr.touches)
            covered = self._covered(tr, on_file)
            relevant = tr.relevant and tr.confidence >= self.settings.relevance_threshold
            if tr.asks_assessor:     # never dropped on triage's word alone: "mark as irrelevant" hid one of the 7 it was tried on (v0.13.1)
                run.asks = True
            if not relevant and not pointed and not tr.asks_assessor:
                return []
            if not relevant and not pointed:      # let through only for the request: an observation of the risk if it supports something
                matters = False
            if ti.lookback and not relevant:      # re-read for one hypothesis: not an observation of the risk, no reason to update
                matters, covered = False, covered or bool(self._live_baselines(on_file))
            signal = None
            if relevant:
                radar = queries[tr.radar] if tr.radar is not None and 0 <= tr.radar < len(queries) else None
                signal = SignalOut(content=SignalContent(**self._content(tr.content)), origin="predefined" if radar else "articulated",
                                   radar=radar)

        # 2. the assessment: verdicts on held hypotheses, new ones. It does not see the baselines
        if matters:
            run.relevant[risk.id] = True
        precedents = op.precedents(risk.id)
        run.saw(*precedents)
        def evidence(hid):   # what is already on file for a hypothesis, neutral facts included: they can combine with this episode
            return [f"({t.stance}) {t.signal.summary}" for t in op.attached(hid)
                    if t.status != "rejected" and t.episode_id != ep.id][-self.settings.max_evidence:]

        def held_view(h):
            return {"id": h.id, "claim": h.claim, "status": h.status, "refines": h.refines, "evidence": evidence(h.id)}
        assess_in = {
            "risk_text": risk.text, "context": ctx, "pointed": pointed,
            "episode": {"text": ep.text, "source": ep.source, "credibility": ep.credibility, "occurred": ep.occurred},
            "signal": None if ti.signal is None else ({**ti.signal.content.model_dump(), "note": ti.signal.note} if ti.signal.content else {"note": ti.signal.note}),
            **({"analyst_reason": ti.reason.strip()} if (ti.reason or "").strip() else {}),
            "detected_signal": None if signal is None or signal.origin == "given" else signal.content.model_dump(),
            "given_hypothesis": None if given_claim is None else {
                "claim": given_claim, "evidence": evidence(given_h.id) if given_h else []},
            "held_hypotheses": [] if given_claim else [held_view(h) for h in self._focus(held, touches, ep.text)],
            "precedents": [{"claim": known[t.hypothesis_id].claim if t.hypothesis_id in known else "", "rationale": t.rationale,
                            "fit": t.fit, "reach": t.reach} for t in precedents],
            "max_new": 0 if given_claim else self.settings.max_trajectories}
        out = self.gw.call("episode.assess", assess_in, recorder=run.rec)

        entries: list[_Entry] = []
        if given_claim is not None:
            v = out.given or GivenUnrelated(stance="unrelated", rationale="The model returned no assessment of the given hypothesis.")
            href = (HypothesisRef(origin="given", id=given_h.id, version=given_h.version, claim=given_h.claim, entities=given_h.entities,
                                  status=given_h.status) if given_h else HypothesisRef(origin="given", claim=given_claim, entities=tuple(v.entities)))
            entries.append(_Entry(href, "neutral" if v.stance == "unrelated" else v.stance, v))   # the analyst asked: always answered
            if given_h is not None:   # a held hypothesis given with an episode (the other layer's look-back, too) may be sharpened
                entries += self._sharpen(op, ep, risk, known, entries, {_norm(given_h.claim), *retired}, run)
        else:
            seen = set(retired)   # a superseded claim is never articulated again (its refinement holds it)
            for v in out.stored:
                h = known.get(v.hypothesis_id)
                if h is None or v.stance == "unrelated" or h.id in seen:
                    continue
                if v.stance == "supports" and v.confidence < self.settings.match_threshold:
                    continue
                seen.add(h.id)
                entries.append(_Entry(HypothesisRef(origin="predefined", id=h.id, version=h.version, claim=h.claim, entities=h.entities,
                                                    match_confidence=round(v.confidence, 3), status=h.status), v.stance, v))
            by_claim = {_norm(h.claim): h for h in known.values()}
            for v in out.stored:   # a held hypothesis whose mechanism the evidence shows works differently: the corrected one is new
                h, rc = known.get(v.hypothesis_id), (v.revised_claim or "").strip()
                if h is None or not rc or _norm(rc) in by_claim or _norm(rc) in seen:
                    continue
                seen.add(_norm(rc))
                entries.append(_Entry(HypothesisRef(origin="articulated", claim=rc, entities=h.entities, refines=h.id), "supports", v))
            for n in out.new[: self.settings.max_trajectories]:
                claim = (n.claim or "").strip()
                if not claim:
                    continue
                h = by_claim.get(_norm(claim))
                if h is not None:      # restated a held (or rejected) hypothesis: it is that one
                    if h.id in seen:
                        continue
                    seen.add(h.id)
                    entries.append(_Entry(HypothesisRef(origin="predefined", id=h.id, version=h.version, claim=h.claim, entities=h.entities,
                                                        match_confidence=1.0, status=h.status), "supports", n))
                    continue
                if _norm(claim) in seen:
                    continue
                seen.add(_norm(claim))
                entries.append(_Entry(HypothesisRef(origin="articulated", claim=claim, entities=tuple(n.entities),
                                                    refines=n.refines if n.refines in known else None), "supports", n))
            entries = [e for e in entries if include_rejected or e.href.status != "rejected"]
            entries += self._sharpen(op, ep, risk, known, entries, seen, run)
            entries += self._join(op, ep, risk, known, entries, seen, assess_in, signal, run)
            entries = self._check(op, ep, risk, entries, assess_in, run)
            if not entries:
                return []
        if signal is None:   # pointed at by the analyst, triage did not see a signal: the layer articulates it
            signal = SignalOut(content=SignalContent(**self._content(out.signal)) if out.signal else SignalContent(summary=ep.text[:140]),
                               origin="articulated")
        elif signal.origin == "articulated" and out.signal is not None:
            signal = SignalOut(content=SignalContent(**self._content(out.signal)), origin="articulated")

        # 3. the baselines, only when there is a hypothesis to compare them with; both rated in one unlabelled list
        sup = [e for e in entries if e.stance == "supports"]
        if sup:
            if not ti.lookback:
                run.relevant[risk.id] = True
            rated = self._baselines(mission, op, ep, risk, on_file, covered, sup, run)
            for e in entries:
                e.baselines = rated

        # 4. targets and baselines, then one standing call for all of them
        rref = RiskRef(risk_id=risk.id, origin=risk_origin)
        built = [self._target(ep, signal, rref, e) for e in entries]
        built = [(t.model_copy(update=self._lambda(ti, op, t.hypothesis)), b) for t, b in built]
        items = [self._attached_items(op, ti, e.href, run) for e in entries]
        anchors = [h.standing if e.href.id and (h := op.hypothesis(e.href.id)) is not None else None for e in entries]
        standings = self._standings(ti, risk, built, items, anchors, run)
        return [AssessmentGroup(target=t, baselines=tuple(b), standing=st) for (t, b), st in zip(built, standings)]

    def _focus(self, held: list[Hypothesis], touches: list[str], text: str) -> list[Hypothesis]:
        """The held hypotheses the assessment sees: those triage said the episode touches, topped up with the ones closest
        in wording, at most `max_held`. All of them made prompts grow with every hypothesis a scenario accumulated (25k
        characters by mid-scenario) and answers outgrow max_tokens (a verdict per hypothesis), which caused most
        validation retries and most of the cost. A restatement of an unseen held claim is still caught by claim matching."""
        n = self.settings.max_held
        by_id = {h.id: h for h in held}
        if n is None:   # v0.6: every hypothesis held under the risk gets a verdict; triage's picks come first
            return [by_id[i] for i in dict.fromkeys(touches) if i in by_id] + [h for h in held if h.id not in set(touches)]
        out = [by_id[i] for i in dict.fromkeys(touches) if i in by_id][:n]
        if len(out) < n:
            words = {w.lower() for w in _TOKEN.findall(text) if len(w) > 3}
            rest = sorted((h for h in held if h not in out and h.status != "rejected"),
                          key=lambda h: -len(words & {w.lower() for w in _TOKEN.findall(h.claim) if len(w) > 3}))
            out += [h for h in rest if words & {w.lower() for w in _TOKEN.findall(h.claim) if len(w) > 3}][: n - len(out)]
        return out

    # ---------------------------------------------------------------- sharpening
    def _sharpen(self, op: OperationalContext, ep: Episode, risk: Risk, known: dict, entries: list, seen: set, run: _Run) -> list:
        """A held hypothesis that this episode supports and that now has `sharpen_after` supporting facts gets one question:
        do the facts together show a more specific mechanism? Live runs showed the model articulates a hypothesis from the
        first facts and then attaches every later, more telling fact to it unchanged ("a chemical leak near Mill Road"
        absorbed the plant's overdue backflow test and the pressure drops); an optional revised claim in the assessment
        was used 2 times in 799 verdicts. A sharper claim becomes a new hypothesis that refines the held one and inherits
        its evidence (spec §5.2b). Hypotheses that already have a refinement are not asked again; their refinement is, once
        it has the facts (inherited ones count). Also asked when a held hypothesis is given with an episode, so a clue the
        other layer re-attaches in its look-back can still change the claim."""
        refined = {h.refines for h in known.values() if h.refines}
        cands = []
        for e in entries:
            h = known.get(e.href.id or "")
            if h is None or e.stance != "supports" or h.id in refined or h.status == "rejected":
                continue
            pool = op.evidence(h.id)   # a refinement or a join counts what it inherited
            facts = list({t.episode_id: t for t in pool if t.stance == "supports" and t.status != "rejected" and t.episode_id != ep.id}.values())
            if len(facts) + 1 >= self.settings.sharpen_after:
                cands.append((e, h, facts))

        def ask(c):
            e, h, facts = c
            return self.gw.call("hypothesis.sharpen", {
                "risk_text": risk.text, "claim": h.claim,
                "facts": [{"summary": t.signal.summary, "rationale": t.rationale} for t in facts[-self.settings.max_evidence:]]
                         + [{"new": True, "episode": ep.text, "rationale": e.verdict.rationale}]}, recorder=run.rec)
        out = []
        for (e, h, _), r in zip(cands, _pmap(ask, cands)):
            claim = (r.sharper_claim or "").strip()
            if not claim or _norm(claim) in seen or any(_norm(claim) == _norm(k.claim) for k in known.values()):
                continue
            seen.add(_norm(claim))
            out.append(_Entry(HypothesisRef(origin="articulated", claim=claim, entities=h.entities, refines=h.id), "supports", e.verdict))
        return out

    # ---------------------------------------------------------------- claim check (v0.8, spec §5.2d)
    def _check(self, op: OperationalContext, ep: Episode, risk: Risk, entries: list, assess_in: dict, run: _Run) -> list:
        """Every claim the layer writes (new, sharpened, revised or joined) is checked before it is kept, in a separate call on
        the fast model: each concrete particular it names must be stated by a source (this episode, a fact on file under
        the risk, the mission background) and no source may contradict it. One long instruction could not both invite the
        conjecture an early signal needs and police the particulars: three wordings on Qwen 3.5 27B swung between missing
        a takeover that was only a conjecture yet (miss_11) and inventing "management blamed the wine" or keeping a bakery
        whose 4 a.m. start contradicts outages from 1 a.m. (miss_ctrl_03, miss_16). A failed claim is dropped; a failed
        sharpening simply does not happen, so the general hypothesis it would have replaced stays held."""
        new = [e for e in entries if e.href.id is None and e.href.origin == "articulated"]
        if not self.settings.claim_check or not new:
            return entries
        sources, seen_ep = [{"index": 0, "source": "this episode", "text": ep.text}], {ep.id}
        for t in reversed(op.trajectories):
            if t.risk_id == risk.id and t.episode_id not in seen_ep and (t.signal.summary or "").strip():
                seen_ep.add(t.episode_id)
                sources.append({"index": len(sources), "source": "fact on file", "text": t.signal.summary})
            if len(sources) > self.settings.max_evidence * 3:
                break
        ctx = assess_in.get("context")
        if ctx:
            sources.append({"index": len(sources), "source": "mission background",
                            "text": ctx if isinstance(ctx, str) else " ".join(map(str, ctx))[:2000]})

        def ask(e):
            return self.gw.call("claim.check", {"risk_text": risk.text, "claim": e.href.claim, "sources": sources}, recorder=run.rec)
        failed = set()
        for e, r in zip(new, _pmap(ask, new)):
            if any(d.shown_by is None or not 0 <= d.shown_by < len(sources) for d in r.details) or r.contradictions:
                failed.add(id(e))
        return [e for e in entries if id(e) not in failed]

    # ---------------------------------------------------------------- joining (v0.6, spec §5.2c)
    def _join(self, op: OperationalContext, ep: Episode, risk: Risk, known: dict, entries: list, seen: set, assess_in: dict,
              signal, run: _Run) -> list:
        """Weak signals rarely each point at their own mechanism: they are often links of one chain, or traces of one cause,
        filed under different hypotheses because each hypothesis was written from the episode that raised it. When this
        episode supports something and the facts on file under the risk sit under at least two hypotheses, ask once: is
        there ONE mechanism that explains this fact and facts under a different hypothesis? A joined claim is then assessed
        against this episode like any given hypothesis (fit, reach, baselines); the other layer's look-back re-reads the
        other facts against it, so its standing is built from proper assessments, never inherited scores. Not asked again
        for hypotheses an earlier join already covers."""
        st = self.settings
        sup = [e for e in entries if e.stance == "supports"]
        if not st.join or not sup:
            return []
        covered = {j for h in known.values() for j in h.joins} | {h.id for h in known.values() if h.joins}
        if all(e.href.id and e.href.id in covered for e in sup):
            return []
        facts, owners = [], []
        for h in known.values():
            if h.status == "rejected" or h.role != "primary":
                continue
            for t in op.attached(h.id):
                if t.stance == "supports" and t.status != "rejected" and t.episode_id != ep.id:
                    facts.append({"fact": t.signal.summary or t.rationale[:200], "hypothesis": h.claim, "episode": t.episode_id})
                    owners.append(h.id)
        facts, owners = facts[-st.max_evidence * 2:], owners[-st.max_evidence * 2:]
        here = (signal.content.summary if signal is not None and signal.content.summary else ep.text)
        e0 = sup[0]
        if len({*owners, e0.href.id or _norm(e0.href.claim)}) < 2 or len({f["episode"] for f in facts} | {ep.id}) < st.join_after:
            return []
        shown = [{"index": i, "fact": f["fact"], "hypothesis": f["hypothesis"]} for i, f in enumerate(facts)]
        shown.append({"index": len(facts), "fact": here, "hypothesis": e0.href.claim, "new": True})
        r = self.gw.call("hypothesis.join", {"risk_text": risk.text, "context": assess_in.get("context"), "facts": shown}, recorder=run.rec)
        claim = (r.claim or "").strip()
        idx = [i for i in dict.fromkeys(r.facts) if 0 <= i <= len(facts)]
        if not claim or len(facts) not in idx or _norm(claim) in seen or any(_norm(claim) == _norm(k.claim) for k in known.values()):
            return []
        joined = sorted({owners[i] for i in idx if i < len(facts)} | ({e0.href.id} if e0.href.id else set()))
        roots = {(op.ancestors(j) or [known.get(j) or op.hypothesis(j)])[-1].id for j in joined}   # v0.7: one lineage is not a join
        if len(roots | ({None} if not e0.href.id else set())) < 2:
            return []
        evidence = [f"(supports) {facts[i]['fact']}" for i in idx if i < len(facts)]
        out = self.gw.call("episode.assess", {**assess_in, "given_hypothesis": {"claim": claim, "evidence": evidence},
                                              "held_hypotheses": [], "max_new": 0}, recorder=run.rec)
        v = out.given
        if v is None or v.stance != "supports":
            return []
        seen.add(_norm(claim))
        return [_Entry(HypothesisRef(origin="articulated", claim=claim, entities=tuple(v.entities) if getattr(v, "entities", None) else (),
                                     joins=tuple(joined) + (() if e0.href.id else (e0.href.claim,))), "supports", v)]

    # ---------------------------------------------------------------- baselines (v0.11, spec §5.3a)
    def _live_baselines(self, on_file: list[Hypothesis]) -> list[dict]:
        return [{"id": h.id, "claim": h.claim} for h in on_file if h.status != "rejected"][: self.settings.max_offered_baselines]

    def _covered(self, tr, on_file: list[Hypothesis]) -> bool:
        """Triage only decides whether an update is needed, never what it says: it sees the hypotheses, the update does not."""
        return bool(set(tr.covered_by) & {b["id"] for b in self._live_baselines(on_file)})

    def _update_baselines(self, mission: MissionContext, op: OperationalContext, ep: Episode, risk: Risk, on_file: list[Hypothesis],
                          run: _Run) -> tuple[NewBaseline, ...]:
        """Adds everyday explanations to a risk's baselines when none on file explains the episode. Written in the same answer
        as the hypothesis they compete with (before v0.10) many merely denied it; written from the episode alone, without the
        risk (v0.10), many explained why the event happened and competed with nothing ("the weather service issued a
        forecast"), yet fitted at 0.95. So: from the risk, as the radars are, and never from a hypothesis."""
        if risk.id not in run.baselines:
            seen = [o for o in op.observations if o.risk_id == risk.id and o.episode_id != ep.id][-self.settings.max_observations:]
            out = self.gw.call("baselines.update", {
                "risk": risk.text, "context": self._snippets(mission, ep.text + " " + risk.text, 4), "max": self.settings.max_baselines,
                "observations": [{"text": o.text, "occurred": o.occurred} for o in seen]
                                + [{"text": ep.text, "occurred": ep.occurred, "new": True}],
                "baselines": [{"claim": h.claim, **({"rejected": True} if h.status == "rejected" else {})} for h in on_file]}, recorder=run.rec)
            got, have = [], {_norm(h.claim) for h in on_file}
            for b in out.baselines:
                if _norm(b.claim) not in have:
                    have.add(_norm(b.claim))
                    got.append(NewBaseline(risk_id=risk.id, claim=b.claim.strip(), ordinary_outcome=b.ordinary_outcome.strip()))
            run.baselines[risk.id] = tuple(got[: self.settings.max_baselines])
        return run.baselines[risk.id]

    def baseline_step(self, mission: MissionContext, op: OperationalContext, ep: Episode, risk: Risk, *, pointed: bool = False) -> dict:
        """Triage and baselines update for one episode and risk, without an assessment: a cheap look at how a risk's baselines
        develop (`python -m testbed.baselines`). As in `assess`, triage sees the hypotheses held in `op` and the update does not.
        `pointed`: the analyst named this risk, so the episode counts whatever triage says."""
        run = _Run()
        on_file = op.baselines_for(risk.id)
        tr = self.gw.call("episode.triage", {
            "risk_text": risk.text, "episode": {"text": ep.text, "source": ep.source}, "held_hypotheses": [{"id": h.id, "claim": h.claim, "status": h.status} for h in op.primaries(risk.id, include_rejected=True)],
            "radars": [{"index": i, "query": q} for i, q in enumerate(self._radar_queries(mission, op, risk, run))],
            "baselines": self._live_baselines(on_file)}, recorder=run.rec)
        relevant = pointed or (tr.relevant and tr.confidence >= self.settings.relevance_threshold)
        covered = self._covered(tr, on_file)
        added = self._update_baselines(mission, op, ep, risk, on_file, run) if relevant and not covered else ()
        return {"relevant": relevant, "covered_by": [i for i in tr.covered_by if covered and op.hypothesis(i)] if relevant else [], "added": added}

    def _baselines(self, mission: MissionContext, op: OperationalContext, ep: Episode, risk: Risk, on_file: list[Hypothesis],
                   covered: bool, sup: list, run: _Run) -> tuple:
        """The risk's baselines, updated if need be, and rated for this episode in one unlabelled list with the supported
        hypotheses, whose fit is set from the same ratings. The assessment does not see the baselines, and the rater does not
        know which explanation is which, so no side can be favoured, whatever the domain (spec §5.3a)."""
        if any(t.role == "baseline" and t.episode_id == ep.id and t.risk_id == risk.id for t in op.trajectories):
            covered = True             # weighed before: a re-read for another hypothesis (a look-back) writes no new ones
        own = () if covered else self._update_baselines(mission, op, ep, risk, on_file, run)
        stored = [h for h in on_file if h.status != "rejected"][: self.settings.max_offered_baselines]
        run.saw(*stored)
        offered = {**{f"new{i + 1}": b for i, b in enumerate(own)}, **{h.id: h for h in stored}}
        if not offered:
            return ()
        listed = [("baseline", k, offered[k].claim) for k in offered] + [("hypothesis", str(i), e.href.claim) for i, e in enumerate(sup)]
        listed.sort(key=lambda x: hashlib.sha256(f"{ep.id}|{x[2]}".encode()).hexdigest())      # an order that says nothing, and is repeatable
        seen = [o for o in op.observations if o.risk_id == risk.id and o.episode_id != ep.id][-self.settings.max_observations:]
        base = {"context": self._snippets(mission, ep.text + " " + risk.text, 4), "earlier": [o.text for o in seen],
                "observation": {"text": ep.text, "source": ep.source, "occurred": ep.occurred}}

        def ask(order):
            out = self.gw.call("explanations.rate", {**base, "explanations": [{"id": f"x{n + 1}", "explanation": listed[i][2]} for n, i in enumerate(order)]},
                               recorder=run.rec)
            got = {r.id: r for r in reversed(out.ratings)}
            return {i: got[f"x{n + 1}"] for n, i in enumerate(order) if f"x{n + 1}" in got}
        # Asked in both orders and averaged (v0.13.3). On 20 observations from all domains, reversing the list moved 28% of the
        # ratings by a step, asking the same question twice 5%, and the average of both orders none.
        idx = list(range(len(listed)))
        first, second = _pmap(ask, [idx, idx[::-1]])
        res = []
        for n, (kind, key, _) in enumerate(listed):
            rs = [o[n] for o in (first, second) if n in o]
            if not rs:
                continue
            r, fit = rs[0], round(sum(x.fit for x in rs) / len(rs), 3)
            if kind == "hypothesis":
                sup[int(key)].fit = fit
                continue
            b = offered[key]
            new = isinstance(b, NewBaseline)
            ref = (HypothesisRef(origin="articulated", claim=b.claim) if new else
                   HypothesisRef(origin="predefined", id=b.id, version=b.version, claim=b.claim, match_confidence=1.0, status=b.status))
            res.append((ref, (b.ordinary_outcome if new else "") or b.claim,
                        f"Shown: {r.shown or 'nothing'}. Assumed: {r.assumed or 'nothing'}.", fit))
        return tuple(res)

    # ---------------------------------------------------------------- one target
    @staticmethod
    def _lambda(ti: TrajectoryInput, op: OperationalContext, href: HypothesisRef) -> dict:
        """Lambda marks the analyst's intuition (spec §3.4): a signal when the analyst connected the episode to a
        hypothesis without a reason; a hypothesis when it is an analyst's without a reason, or the layer's refinement of such a one. What the
        layer raised itself carries its reasoning and is never Lambda; baselines never are."""
        h = op.hypothesis(href.id) if href.id else None
        if h is not None:
            lam_h = h.is_lambda
        elif href.origin == "given":                       # the analyst's new hypothesis, given with this episode
            lam_h = ti.intuition
        elif href.refines:                                 # a refinement inherits its parent's
            parent = op.hypothesis(href.refines)
            lam_h = bool(parent and parent.is_lambda)
        else:
            lam_h = False
        return {"lambda_signal": ti.intuition, "lambda_hypothesis": lam_h}

    def _target(self, ep: Episode, signal: SignalOut, rref: RiskRef, e: "_Entry"):
        v = e.verdict
        baselines = [AssessedTrajectory(episode_id=ep.id, role="baseline", signal=signal, risk=rref, hypothesis=ref, score=round(b_fit, 3),
                                        reach=0.0, fit=round(b_fit, 3), ordinary_outcome=outcome, rationale=why)
                     for ref, outcome, why, b_fit in (e.baselines if e.stance == "supports" else ())
                     if _norm(ref.claim) != _norm(e.href.claim)]   # never against itself
        fit, reach = round(v.fit if e.fit is None else e.fit, 3), round(v.reach, 3)
        if e.stance in ("weakens", "neutral"):   # no support: standing weighs counter-evidence against it, and ignores neutral
            fit, reach, score = round(min(v.fit, 0.3), 3), 0.0, 0.0
        else:
            # With no baseline left to compare with, the hypothesis has beaten nothing: no advantage, not a full one (v0.10)
            best_b = max((b.fit for b in baselines), default=fit)
            tailored = e.href.origin == "articulated" and not e.href.refines and not e.href.joins   # written from this episode alone
            if tailored and self.settings.new_hypothesis_score == "margin":
                score = score_margin(reach, fit - best_b, signal.content.specificity, ep.credibility)
            else:
                score = score_from(reach, fit, fit - best_b, signal.content.specificity, ep.credibility)
        target = AssessedTrajectory(episode_id=ep.id, role="primary", signal=signal, hypothesis=e.href, risk=rref, score=score,
                                    reach=reach, fit=fit, missing=tuple(v.missing), rationale=v.rationale, stance=e.stance)
        return target, baselines

    # ---------------------------------------------------------------- standing
    def _attached_items(self, op: OperationalContext, ti: TrajectoryInput, href: HypothesisRef, run: _Run) -> list[dict]:
        """Trajectories that count toward a hypothesis's standing. A refinement inherits its lineage's (spec §5.2b) and a
        join the evidence of the hypotheses it joins (§5.2c, v0.9): the facts that led to the claim support it too."""
        pw = self.settings.proposed_weight
        h = op.hypothesis(href.id) if href.id else None
        if h is None and href.claim:   # a claim the case already holds word for word is that hypothesis (the casebook maps it so)
            h = next((x for x in op.hypotheses if x.role == "primary" and _norm(x.claim) == _norm(href.claim)), None)
        held = op.evidence(h.id) if h is not None else op.evidence(None, refines=href.refines, joins=tuple(href.joins))   # a held one: as stored
        attached = held[-self.settings.max_attached:]
        attached = [t for t in attached if t.episode_id != ti.episode.id]   # re-assessing an episode replaces its own trajectory
        run.saw(*attached)
        return [{"id": t.id, "status": t.status, "stance": t.stance, "weight": weight_of(t.status, pw), "score": t.score, "fit": t.fit,
                 "reach": t.reach, "occurred": t.occurred, "summary": t.signal.summary, "rationale": t.rationale} for t in attached]

    def _this(self, ti: TrajectoryInput, target: AssessedTrajectory) -> dict:
        analysts_own = ti.signal is not None and ti.hypothesis is not None
        return {"id": f"this:{ti.episode.id}", "status": "this", "stance": target.stance,
                "weight": 1.0 if analysts_own else self.settings.proposed_weight, "score": target.score, "fit": target.fit,
                "reach": target.reach, "occurred": ti.episode.occurred if isinstance(ti.episode.occurred, str) else None,
                "summary": target.signal.content.summary, "rationale": target.rationale}

    def _standings(self, ti: TrajectoryInput, risk: Risk, built: list, items: list[list[dict]], anchors: list[float | None],
                   run: _Run) -> list[Standing]:
        """Standing of every touched hypothesis, before and after this episode (spec §5.3, §5.2a). Judged together in one
        call; a supporting trajectory never lowers standing, a weakening one never raises it. When the other layer kept the
        standing last reported for a hypothesis (v3.2), that is `before`: standing becomes a chain of updates instead of
        being re-judged from scratch, which drifted by up to 0.25 between consecutive episodes."""
        anchors = [a if a is not None and any(i["weight"] > 0 for i in it) else None for a, it in zip(anchors, items)]
        thises = [self._this(ti, t) for t, _ in built]
        if self.settings.standing == "noisy_or":
            raw = [(noisy_or(it), noisy_or(it + [th]), "noisy-OR of weighted scores") for it, th in zip(items, thises)]   # deterministic: no anchor needed
        else:
            keys = [f"h{i + 1}" for i in range(len(built))]
            fields = ("status", "stance", "weight", "score", "fit", "reach", "occurred", "summary", "rationale")
            out = self.gw.call("standing.judge", {"risk_text": risk.text, "hypotheses": [
                {"key": k, "claim": t.hypothesis.claim, "baselines": sorted({b.hypothesis.claim for b in bl}),
                 "trajectories": [{f: i[f] for f in fields} for i in it], "this": {f: th[f] for f in fields},
                 **({"before": a} if a is not None else {})}
                for k, (t, bl), it, th, a in zip(keys, built, items, thises, anchors)]}, recorder=run.rec)
            got = {x.key: x for x in out.standings}
            raw = []
            for k, it, a in zip(keys, items, anchors):
                x = got.get(k)
                before = a if a is not None else (_clip(x.before) if x is not None and any(i["weight"] > 0 for i in it) else 0.0)
                raw.append((before, _clip(x.value) if x is not None else before, x.rationale if x is not None else "no judgment returned"))
        res, cap = [], self.settings.unconfirmed_cap
        for (before, value, why), (t, _), it, th in zip(raw, built, items, thises):
            if not (th["weight"] >= 1.0 or any(i["status"] == "confirmed" for i in it)):   # the layer's own proposals only
                before, value = min(before, cap), min(value, cap)
            if t.stance == "neutral":    # the episode does not bear on the hypothesis: standing unchanged
                value = before
            elif t.stance == "weakens":    # the judge must lower it; if it did not, damp like the noisy-OR baseline does
                value = value if value < before else round(before * weaken_factor(th["weight"], th.get("fit")), 3)
            else:
                value = max(value, before)
            res.append(Standing(value=value, without=before, delta=round(value - before, 3), used=uses(it + [th]), rationale=why))
        return res

    # ================================================================ helpers
    def _radar_queries(self, mission: MissionContext, op: OperationalContext, risk: Risk, run: _Run) -> list[str]:
        """Radars come from the risk and the mission documents only (spec §5.2c). Deriving them from the held hypotheses
        made them look only where the analyst already looks; the hypotheses reach triage by a separate path instead."""
        key = (mission.version, risk.id)
        with self._lock:
            if key in self._radars:
                return self._radars[key]
        out = self.gw.call("radar.derive", {"risk_text": risk.text, "context": self._snippets(mission, risk.text, 6)}, recorder=run.rec)
        qs = [r.query.strip() for r in out.radars if r.query.strip()]
        with self._lock:
            self._radars[key] = qs
        return qs

    @staticmethod
    def _snippets(mission: MissionContext, query: str, k: int) -> list[str]:
        q = {t.lower() for t in _TOKEN.findall(query) if len(t) > 2}
        scored = []
        for d in mission.documents:
            tl = [t.lower() for t in _TOKEN.findall(d.title + " " + d.text)]
            hits = sum(1 for t in tl if t in q)
            if hits:
                scored.append((hits / (1 + len(tl) ** 0.5), d))
        scored.sort(key=lambda x: -x[0])
        return [f"[{d.title or d.id}] {d.text[:600]}" for _, d in scored[:k]]

    @staticmethod
    def _content(c) -> dict:
        if c is None:
            return {}
        d = c.model_dump() if hasattr(c, "model_dump") else dict(c)
        d["modifiers"] = tuple(d.get("modifiers") or ())
        d["entities"] = tuple(d.get("entities") or ())
        return {k: v for k, v in d.items() if k in SignalContent.model_fields}

    @staticmethod
    def _strip(g: AssessmentGroup) -> AssessmentGroup:
        return g.model_copy(update={
            "target": g.target.model_copy(update={"rationale": None}),
            "baselines": tuple(b.model_copy(update={"rationale": None}) for b in g.baselines),
            "standing": g.standing.model_copy(update={"rationale": None})})


_default: Core | None = None


def assess(mission: MissionContext, operational: OperationalContext, trajectory: TrajectoryInput, *,
           scope: str = "given", detail: str = "full") -> Assessment:
    """Module-level convenience: one shared Core built from the environment (MISTABRA_* variables)."""
    global _default
    if _default is None:
        _default = Core()
    return _default.assess(mission, operational, trajectory, scope=scope, detail=detail)
