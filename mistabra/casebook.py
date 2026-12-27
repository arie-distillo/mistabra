"""Casebook — the layer above the core: it keeps a case and drives the core episode by episode.

The core (`Core.assess`) is stateless by design: it assesses one episode against the contexts it is given and returns
what it found. Something has to keep the case between calls. The Casebook does:

- keeps the operational context: hypotheses (the analyst's and the layer's) and every trajectory returned;
- `ingest(episode)`: calls the core with the current context and stores what comes back;
- look-back: when a hypothesis appears, re-submits recent episodes that bore on nothing against it (a clue that came
  before the hypothesis it supports would otherwise never be seen again);
- records analyst decisions (confirm / reject a trajectory, support / reject / reopen a hypothesis) with who, when
  and why, next to the assessment they are about: the audit trail, and later the data a decision model learns from;
- persists to SQLite when given a path, or lives in memory.

    from mistabra.core import Core, Episode, Settings
    from mistabra.casebook import Casebook

    case = Casebook(Core(Settings.from_env()), mission, path="case.sqlite")
    h = case.add_hypothesis("The fleet stalled because the routing server was attacked.", risk="fleet")
    result = case.ingest(Episode(id="e1", text="..."))
    case.confirm(result.trajectories[0], by="arie", note="matches the service tickets")
    case.export("feedback.jsonl")    # assessments joined with the analyst's decisions on them
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import Field

from .core import Core
from .core.llm.prompts import MATERIAL, Out, Prompt
from .core.scoring import noisy_or, weight_of
from .core.types import (
    Assessment,
    Episode,
    Hypothesis,
    HypothesisRef,
    MissionContext,
    Observation,
    OperationalContext,
    SignalDraft,
    StoredTrajectory,
    TrajectoryInput,
)


def _norm(s: str) -> str:
    return " ".join(re.findall(r"\w+", (s or "").lower()))


class _Pick(Out):
    indices: list[int] = Field(default_factory=list)
    why: str = ""


LOOKBACK = Prompt("lookback.select", "2", "You help an analyst re-read earlier reports in the light of a new hypothesis. " + MATERIAL,
                  "A new hypothesis has just been formed. Below are earlier episodes that, when they arrived, bore on nothing. Which of "
                  "them could bear on this hypothesis, for or against it, now that it exists? Pick only those with a concrete link "
                  "(the same place, system, actor, object or mechanism); most will have none. Return their indices, best first, at "
                  "most `max`. Schema: {\"indices\":[int],\"why\":str}", _Pick, "fast")


@dataclass
class LookBack:
    episode_id: str
    hypothesis_id: str
    group: object                       # the AssessmentGroup the re-assessment returned


@dataclass
class Ingested:
    """What one `ingest` did: the core's assessment, the stored id of each group's hypothesis and trajectory (in the
    order of `assessment.groups`), the hypotheses it created, and what the look-back re-attached."""
    assessment: Assessment
    hypothesis_ids: list[str]
    trajectories: list[str]
    created: list[str]
    lookback: list[LookBack] = field(default_factory=list)
    calls: list = field(default_factory=list)     # model call records of the assessment and of the look-back


class Casebook:
    def __init__(self, core: Core, mission: MissionContext, operational: OperationalContext | None = None, *,
                 path: str | Path | None = None, lookback: bool = True, window: int = 20, per_hypothesis: int = 4,
                 lookback_budget: int | None = None):
        """`lookback_budget`: at most this many re-assessments over the Casebook's life (each costs 2-3 model calls);
        None = no limit. `window`: how many recent episodes are candidates for a look-back (v0.6: every episode not yet
        attached to that hypothesis, whether or not it supports another one: an episode may support several hypotheses, and
        a hypothesis that joins several facts, or the analyst's own, must be able to collect them); `per_hypothesis`: how
        many of them a new hypothesis re-reads at most."""
        self.core, self.mission = core, mission
        self.lookback_on, self.window, self.per_hypothesis = lookback, window, per_hypothesis
        self.lookback_budget = lookback_budget
        self.hyps: list[Hypothesis] = list(operational.hypotheses) if operational else []
        self.trs: list[StoredTrajectory] = list(operational.trajectories) if operational else []
        self.unattached: list[dict] = []          # {"episode": Episode json, "risk": str|None}
        self.assessments: list[dict] = []         # audit: one record per core call
        self.decisions: list[dict] = []           # audit: one record per analyst decision
        self.traj_assessment: dict[str, str] = {}  # trajectory id -> assessment id it came from
        self.observations: list[Observation] = list(operational.observations) if operational else []   # per risk: what its baselines must explain
        self._n = {"H": 0, "N": 0, "B": 0, "T": 0, "A": 0, "D": 0}
        self._lock = threading.Lock()
        self.path = Path(path) if path else None
        if self.path and self.path.exists():
            self._load()

    # ================================================================ the case
    @property
    def op(self) -> OperationalContext:
        return OperationalContext(hypotheses=tuple(self.hyps), trajectories=tuple(self.trs), observations=tuple(self.observations))

    def hypothesis(self, hid: str) -> Hypothesis | None:
        return next((h for h in self.hyps if h.id == hid), None)

    def hypotheses(self, risk: str | None = None, *, include_baselines: bool = False) -> list[Hypothesis]:
        return [h for h in self.hyps if (risk is None or h.risk_id == risk) and (include_baselines or h.role == "primary")]

    def trajectories(self, hid: str | None = None) -> list[StoredTrajectory]:
        return [t for t in self.trs if hid is None or t.hypothesis_id == hid]

    def add_hypothesis(self, claim: str, *, risk: str, entities: tuple[str, ...] = (), author: str = "analyst",
                       reason: str | None = None) -> str:
        """An analyst's own hypothesis (status open). Without a `reason` it is an intuition: a Lambda hypothesis (spec §3.4).
        Call `look_back(hid)` to re-read earlier unattached episodes for it."""
        reason = (reason or "").strip() or None
        with self._lock:
            hid = self._next("H")
            self.hyps.append(Hypothesis(id=hid, risk_id=risk, claim=claim, entities=tuple(entities), author=author, role="primary",
                                        status="open", reason=reason, is_lambda=author == "analyst" and reason is None))
            self._save()
        return hid

    def look_back(self, hid: str) -> tuple[list[LookBack], list]:
        """Re-read the recent episodes not yet attached to one hypothesis (as `ingest` does for the hypotheses it creates).
        Returns the trajectories found and the model call records. Costs one fast call plus 2-3 calls per re-read."""
        h = self.hypothesis(hid)
        if h is None:
            raise KeyError(f"no hypothesis {hid!r}")
        if h.status == "rejected" or h.role != "primary":
            return [], []
        calls: list = []
        return self._look_back([h], calls), calls

    def update_hypothesis(self, hid: str, claim: str, *, by: str | None = None, note: str = "") -> None:
        """Rephrase a hypothesis. Its version goes up (assessments record the version they read) and the change is kept
        as a decision; trajectories already attached stay, so re-read them if the meaning changed."""
        claim = claim.strip()
        if not claim:
            raise ValueError("a hypothesis needs a claim")
        with self._lock:
            i = self._find(hid)
            h = self.hyps[i]
            if claim == h.claim:
                return
            self.hyps[i] = h.model_copy(update={"claim": claim, "version": h.version + 1})
            self._decide("hypothesis", hid, h.status, by, note, previous=h.status, extra={"claim": claim, "previous_claim": h.claim})

    def restand(self, hid: str) -> tuple[float | None, float]:
        """Recompute a hypothesis's standing from its attached trajectories as they stand now (after analyst decisions
        changed their weights): confirmed weighs 1, rejected 0, proposed `proposed_weight`; capped at `unconfirmed_cap`
        while nothing attached is confirmed. Deterministic noisy-OR, whatever `Settings.standing` is (the judged
        strategy needs an episode to judge). Returns (before, after) and keeps `after` as the hypothesis's standing."""
        with self._lock:
            out = self._restand(hid)
            self._save()
        return out

    def _restand(self, hid: str) -> tuple[float | None, float]:
        st = self.core.settings
        if True:
            i = self._find(hid)
            h = self.hyps[i]
            attached = self.op.evidence(hid)[-st.max_attached:]   # with what it inherits (v0.9)
            items = [{"stance": t.stance, "score": t.score, "fit": t.fit, "weight": weight_of(t.status, st.proposed_weight)} for t in attached]
            value = noisy_or(items)
            if not any(t.status == "confirmed" for t in attached):
                value = min(value, st.unconfirmed_cap)
            before = h.standing
            self.hyps[i] = h.model_copy(update={"standing": value})
        return before, value

    def restand_affected(self, hid: str) -> dict[str, tuple[float | None, float]]:
        """`restand` this hypothesis and every held one that inherits from it (refinements, joins; v0.9.1): a decision on
        one link changes all of their standings. {id: (before, after)}, this one first."""
        with self._lock:
            out = {hid: self._restand(hid)}
            for d in self.op.dependents(hid):
                out[d.id] = self._restand(d.id)
            self._save()
        return out

    def set_mission(self, mission: MissionContext) -> None:
        """Replace the mission (documents and risks) of an open case. The version must change: assessments record the
        version they were made under, so two different missions must never share one."""
        if mission.version == self.mission.version:
            raise ValueError(f"mission version {mission.version!r} is already the current one")
        with self._lock:
            self.mission = mission
            self._save()

    def episodes(self) -> list[Episode]:
        """Every episode the case has seen, attached to a hypothesis or not, in the order they were first assessed."""
        seen: dict[str, Episode] = {}
        for a in self.assessments:
            e = a.get("episode") or {}
            if e.get("id") and e["id"] not in seen:
                seen[e["id"]] = Episode.model_validate(e)
        for u in self.unattached:
            e = u["episode"]
            if e["id"] not in seen:
                seen[e["id"]] = Episode.model_validate(e)
        return list(seen.values())

    def assessment_for(self, trajectory_id: str) -> dict | None:
        """The stored assessment record a trajectory came from: episode, full core output (provenance included)."""
        aid = self.traj_assessment.get(trajectory_id)
        return next((a for a in self.assessments if a["id"] == aid), None) if aid else None

    def decisions_on(self, target: str | None = None) -> list[dict]:
        """Analyst decisions, all of them or those on one trajectory or hypothesis, oldest first."""
        return [d for d in self.decisions if target is None or d["target"] == target]

    # ================================================================ ingest
    def ingest(self, episode: Episode, *, signal: SignalDraft | None = None, hypothesis=None, risk: str | None = None,
               reason: str | None = None, scope: str = "given", detail: str = "full") -> Ingested:
        """Assess one episode against the case as it stands, keep what comes back, then look back if it created a
        hypothesis. An episode the analyst connects to a hypothesis without a `reason` is an intuition: its
        trajectory carries a Lambda signal. Model errors propagate (nothing is stored for a failed call)."""
        before = {h.id for h in self.hyps}
        a = self.core.assess(self.mission, self.op, TrajectoryInput(episode=episode, signal=signal, hypothesis=hypothesis, risk=risk,
                                                                    reason=reason), scope=scope, detail=detail)
        with self._lock:
            self._keep_baselines(a, episode)
            hids, tids = self._keep(a, episode)
            if not a.groups and hypothesis is None:
                self.unattached.append({"episode": episode.model_dump(mode="json"), "risk": risk})
            created = [h.id for h in self.hyps if h.id not in before and h.role == "primary"]
            self._save()
        out = Ingested(assessment=a, hypothesis_ids=hids, trajectories=tids, created=created, calls=list(a.provenance.calls))
        if self.lookback_on and created:
            out.lookback = self._look_back([self.hypothesis(h) for h in created if self.hypothesis(h).status != "rejected"], out.calls)
        return out

    def _look_back(self, new: list[Hypothesis], calls: list) -> list[LookBack]:
        found = []
        for h in new:
            if self.lookback_budget is not None and self.lookback_budget <= 0:
                break
            mine = {t.episode_id for t in self.op.evidence(h.id)}   # what it already counts needs no re-reading (v0.7, v0.9.1)
            cands = [{"episode": e.model_dump(mode="json")} for e in self.episodes() if e.id not in mine][-self.window:]
            if not cands:
                continue
            picked = self._pick(h, cands)
            if self.lookback_budget is not None:
                picked = picked[: self.lookback_budget]
                self.lookback_budget -= len(picked)
            for u in picked:
                ep = Episode.model_validate(u["episode"])
                b = self.core.assess(self.mission, self.op, TrajectoryInput(episode=ep, hypothesis=h.id, risk=h.risk_id, lookback=True))
                calls += b.provenance.calls
                with self._lock:
                    self._keep_baselines(b, ep)
                    self._save()
                kept = [g for g in b.groups if g.target.stance in ("supports", "weakens")
                        and (g.target.hypothesis.id == h.id or g.target.hypothesis.refines == h.id)]   # + a sharpening it caused
                if not kept:
                    continue
                b = b.model_copy(update={"groups": tuple(kept)})
                with self._lock:
                    hids, _ = self._keep(b, ep, lookback_for=h.id)
                    if any(g.target.stance == "supports" for g in kept) and u in self.unattached:
                        self.unattached.remove(u)   # now evidence of that hypothesis (and reaches sharpening with it)
                    self._save()
                found += [LookBack(episode_id=ep.id, hypothesis_id=hid, group=g) for g, hid in zip(b.groups, hids)]
        return found

    def _pick(self, h: Hypothesis, cands: list[dict]) -> list[dict]:
        """One fast-model call picks which earlier episodes to re-assess (a full re-assessment costs 2-3 calls each)."""
        risk_text = next((r.text for r in self.mission.risks if r.id == h.risk_id), "")
        out = self.core.gw.call(LOOKBACK.id, {"risk_text": risk_text, "hypothesis": h.claim, "max": self.per_hypothesis,
                                              "episodes": [{"index": i, "text": c["episode"]["text"]} for i, c in enumerate(cands)]},
                                prompt=LOOKBACK)
        return [cands[i] for i in dict.fromkeys(out.indices) if 0 <= i < len(cands)][: self.per_hypothesis]

    def _keep_baselines(self, a: Assessment, ep: Episode) -> None:
        """A risk's baselines and observations are kept whether or not the episode supported a hypothesis (v0.11)."""
        for b in a.new_baselines:
            self._hyp_id(HypothesisRef(origin="articulated", claim=b.claim), b.risk_id, "baseline")
        gone = {(rid, ep.id) for rid in a.relevant_to}
        self.observations = [o for o in self.observations if (o.risk_id, o.episode_id) not in gone]
        self.observations += [Observation(risk_id=rid, episode_id=ep.id, text=ep.text, occurred=ep.occurred if isinstance(ep.occurred, str) else None)
                              for rid in a.relevant_to]

    # ================================================================ keeping what the core returned
    def _keep(self, a: Assessment, episode: Episode, lookback_for: str | None = None) -> tuple[list[str], list[str]]:
        aid = self._next("A")
        occ = episode.occurred if isinstance(episode.occurred, str) else None
        n = len(a.groups)
        hids, tids = [""] * n, [""] * n   # in the order of a.groups (callers pair them by position)
        for k in sorted(range(n), key=lambda k: bool(a.groups[k].target.hypothesis.joins)):   # joins last: they may name a part written here
            g = a.groups[k]
            t = g.target
            risk_id = t.risk.risk_id
            hid = self._hyp_id(t.hypothesis, risk_id, "primary", lam=t.lambda_hypothesis)
            hids[k] = hid
            i = self._find(hid)
            self.hyps[i] = self.hyps[i].model_copy(update={"standing": g.standing.value})   # anchors the next judgment (§5.2b)
            self.trs = [x for x in self.trs if not (x.episode_id == t.episode_id and x.hypothesis_id == hid)]
            tid = f"{self._next('T')}-{t.episode_id}-{hid}"
            self.trs.append(StoredTrajectory(id=tid, episode_id=t.episode_id, occurred=occ, hypothesis_id=hid, risk_id=risk_id,
                                             role="primary", signal=t.signal.content, score=t.score, fit=t.fit, reach=t.reach,
                                             rationale=t.rationale or "", stance=t.stance, status="proposed",
                                             lambda_signal=t.lambda_signal))
            tids[k] = tid
            self.traj_assessment[tid] = aid
            for b in g.baselines:
                bid = self._hyp_id(b.hypothesis, risk_id, "baseline", baseline_of=hid)
                # one trajectory per episode and baseline, however many hypotheses it is weighed against (v0.10)
                self.trs = [x for x in self.trs if not (x.role == "baseline" and x.episode_id == t.episode_id and x.hypothesis_id == bid)]
                btid = f"{self._next('T')}-{t.episode_id}-{bid}"
                self.trs.append(StoredTrajectory(id=btid, episode_id=t.episode_id, occurred=occ, hypothesis_id=bid, risk_id=risk_id,
                                                 role="baseline", signal=b.signal.content, score=b.score, fit=b.fit, reach=0.0,
                                                 rationale=b.rationale or "", ordinary_outcome=b.ordinary_outcome, status="proposed"))
        moved = {}   # v0.9.1: held hypotheses inheriting from what this assessment touched (joins, refinements) move with it
        op = self.op
        joined_here = [h for h in dict.fromkeys(hids) if (op.hypothesis(h) and op.hypothesis(h).joins)]   # their parts are named now
        for d in [*joined_here, *{d.id: d for hid in dict.fromkeys(hids) for d in op.dependents(hid) if d.id not in hids}]:
            before, after = self._restand(d)
            if before is None or round(after, 3) != round(before, 3):
                moved[d] = round(after, 3)
        self.assessments.append({"id": aid, "at": _now(), "episode": episode.model_dump(mode="json"), "lookback_for": lookback_for,
                                 "assessment": a.model_dump(mode="json", by_alias=True), "trajectories": tids, "hypotheses": hids,
                                 "dependents": moved})
        return hids, tids

    def _hyp_id(self, ref: HypothesisRef, risk_id: str, role: str, baseline_of: str | None = None, lam: bool = False) -> str:
        def compete(hid: str) -> str:
            i = self._find(hid)
            if baseline_of and baseline_of not in self.hyps[i].baseline_of:
                self.hyps[i] = self.hyps[i].model_copy(update={"baseline_of": self.hyps[i].baseline_of + (baseline_of,)})
            return hid
        if ref.id and self.hypothesis(ref.id) is not None:
            return compete(ref.id)
        same = next((h for h in self.hyps if h.risk_id == risk_id and h.role == role and _norm(h.claim) == _norm(ref.claim)), None)
        if same:
            return compete(same.id) if role == "baseline" else self._live(same).id
        given = ref.origin == "given"
        if role == "primary" and ref.refines:   # v0.9.1: one live refinement per hypothesis; a sharper one refines the current form
            ref = ref.model_copy(update={"refines": self.op.tip(ref.refines)})
        if role == "primary" and ref.joins:     # v0.9.1: a part written by the same episode is named by its claim: store its id
            op = self.op
            ref = ref.model_copy(update={"joins": tuple(dict.fromkeys(x for x in (op.part(j) for j in ref.joins) if x))})
        hid = self._next("B" if role == "baseline" else ("H" if given else "N"))
        self.hyps.append(Hypothesis(id=hid, risk_id=risk_id, claim=ref.claim, entities=ref.entities, author="analyst" if given else "system",
                                    role=role, is_lambda=lam and role == "primary",
                                    status="open" if given else "proposed", baseline_of=(baseline_of,) if baseline_of else (),
                                    refines=ref.refines, joins=ref.joins))
        if role == "primary" and ref.refines:
            self._supersede(ref.refines, hid)
        return hid

    def _supersede(self, parent_id: str, child_id: str) -> None:
        """v0.7: Mistabra's own hypothesis gives way to its sharper version. Keeping both left the case with chains of
        near-identical claims (up to 14 in one testbed case, seven tied at the cap) that joins then combined again. The
        refinement inherits the parent's evidence, the parent stays in the record (status superseded, with a decision).
        An analyst's hypothesis is never retired by the layer: it stays held beside its refinement."""
        i = self._find(parent_id)
        p = self.hyps[i]
        if p.author != "system" or p.status not in ("proposed", "open"):
            return
        self.hyps[i] = p.model_copy(update={"status": "superseded", "version": p.version + 1})
        self._decide("hypothesis", parent_id, "superseded", "mistabra", f"refined by {child_id}", previous=p.status,
                     extra={"by_hypothesis": child_id})

    def _live(self, h: Hypothesis) -> Hypothesis:
        """A superseded hypothesis's current form: its latest live refinement (itself if none)."""
        for _ in range(20):
            if h.status != "superseded":
                return h
            nxt = next((x for x in self.hyps if x.refines == h.id and x.role == "primary"), None)
            if nxt is None:
                return h
            h = nxt
        return h

    # ================================================================ analyst decisions
    def confirm(self, trajectory_id: str, *, by: str | None = None, note: str = "") -> None:
        """The analyst confirms a trajectory: it now counts fully (weight 1) toward its hypothesis."""
        self._set_trajectory(trajectory_id, "confirmed", by, note)

    def reject(self, trajectory_id: str, *, by: str | None = None, note: str = "") -> None:
        """The analyst rejects a trajectory: it no longer counts."""
        self._set_trajectory(trajectory_id, "rejected", by, note)

    def support_hypothesis(self, hid: str, *, by: str | None = None, note: str = "") -> None:
        self._set_hypothesis(hid, "supported", by, note)

    def reject_hypothesis(self, hid: str, *, by: str | None = None, note: str = "") -> None:
        """Rejected hypotheses are never articulated again."""
        self._set_hypothesis(hid, "rejected", by, note)

    def reopen_hypothesis(self, hid: str, *, by: str | None = None, note: str = "") -> None:
        self._set_hypothesis(hid, "open", by, note)

    def _set_trajectory(self, tid: str, status: str, by, note):
        with self._lock:
            i = next((k for k, t in enumerate(self.trs) if t.id == tid), None)
            if i is None:
                raise KeyError(f"no trajectory {tid!r}")
            t = self.trs[i]
            self.trs[i] = t.model_copy(update={"status": status})
            h = self._find(t.hypothesis_id)
            self.hyps[h] = self.hyps[h].model_copy(update={"standing": None})   # evidence weights changed: re-judge (§5.2b)
            self._decide("trajectory", tid, status, by, note, previous=t.status)

    def _set_hypothesis(self, hid: str, status: str, by, note):
        with self._lock:
            i = self._find(hid)
            h = self.hyps[i]
            self.hyps[i] = h.model_copy(update={"status": status, "version": h.version + 1})
            self._decide("hypothesis", hid, status, by, note, previous=h.status)

    def _decide(self, kind, target, status, by, note, previous, extra: dict | None = None):
        self.decisions.append({"id": self._next("D"), "at": _now(), "by": by, "kind": kind, "target": target, "status": status,
                               "previous": previous, "note": note, "assessment": self.traj_assessment.get(target), **(extra or {})})
        self._save()

    # ================================================================ export
    def export(self, path: str | Path) -> int:
        """One JSON line per analyst decision on a trajectory: the decision, the trajectory, and the assessment it came
        from (episode and full output). This is the feedback a decision model can later be trained and calibrated on.
        Returns the number of lines written."""
        by_id = {a["id"]: a for a in self.assessments}
        trs = {t.id: t for t in self.trs}
        n = 0
        with Path(path).open("w", encoding="utf-8") as f:
            for d in self.decisions:
                if d["kind"] != "trajectory":
                    continue
                a = by_id.get(d["assessment"] or "")
                t = trs.get(d["target"])
                f.write(json.dumps({"decision": d, "trajectory": t.model_dump(mode="json") if t else None,
                                    "hypothesis": (h.model_dump(mode="json") if t and (h := self.hypothesis(t.hypothesis_id)) else None),
                                    "episode": a["episode"] if a else None, "assessment": a["assessment"] if a else None},
                                   ensure_ascii=False) + "\n")
                n += 1
        return n

    # ================================================================ persistence
    def _next(self, prefix: str) -> str:
        self._n[prefix] += 1
        return f"{prefix}{self._n[prefix]}"

    def _find(self, hid: str) -> int:
        return next(i for i, h in enumerate(self.hyps) if h.id == hid)

    def _state(self) -> dict:
        return {"hypotheses": [h.model_dump(mode="json", by_alias=True) for h in self.hyps],
                "trajectories": [t.model_dump(mode="json") for t in self.trs], "unattached": self.unattached,
                "assessments": self.assessments, "decisions": self.decisions, "traj_assessment": self.traj_assessment,
                "observations": [o.model_dump(mode="json") for o in self.observations], "counters": self._n, "mission_version": self.mission.version, "format": FORMAT}

    def _save(self):
        if self.path is None:
            return
        db = sqlite3.connect(self.path)
        try:
            db.execute("CREATE TABLE IF NOT EXISTS casebook (key TEXT PRIMARY KEY, value TEXT)")
            db.executemany("INSERT OR REPLACE INTO casebook VALUES (?, ?)", [(k, json.dumps(v)) for k, v in self._state().items()])
            db.commit()
        finally:
            db.close()

    def _load(self):
        db = sqlite3.connect(self.path)
        try:
            rows = dict(db.execute("SELECT key, value FROM casebook").fetchall())
        except sqlite3.OperationalError:
            return
        finally:
            db.close()
        st = {k: json.loads(v) for k, v in rows.items()}
        self.hyps = [Hypothesis.model_validate(h) for h in st.get("hypotheses", [])]
        if st.get("format", 1) < 2:
            self.hyps = _relabel_lambda(self.hyps)
        self.trs = [StoredTrajectory.model_validate(t) for t in st.get("trajectories", [])]
        self.unattached, self.assessments = st.get("unattached", []), st.get("assessments", [])
        self.decisions, self.traj_assessment = st.get("decisions", []), st.get("traj_assessment", {})
        self.observations = [Observation.model_validate(o) for o in st.get("observations", [])]
        self._n.update(st.get("counters", {}))


FORMAT = 2   # 2 (v0.5): Lambda = the analyst's intuition


def _relabel_lambda(hyps: list[Hypothesis]) -> list[Hypothesis]:
    """Casebooks written before v0.5 marked as Lambda what the layer articulated. Now Lambda is the analyst's intuition:
    their hypotheses (none recorded a reason then) and the layer's refinements of them. Trajectories written then keep
    lambda_signal false: which ones came from an intuition was not recorded."""
    by_id = {h.id: h for h in hyps}

    def lam(h: Hypothesis, depth: int = 0) -> bool:
        if h.role != "primary":
            return False
        if h.author == "analyst":
            return not h.reason
        parent = by_id.get(h.refines or "")
        return bool(parent and depth < 20 and lam(parent, depth + 1))
    return [h.model_copy(update={"is_lambda": lam(h)}) for h in hyps]


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")
