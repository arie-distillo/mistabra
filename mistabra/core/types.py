"""Public types of the Mistabra Core API (spec v3, sections 3–4).

Inputs: MissionContext, OperationalContext, TrajectoryInput. Output: Assessment.
All models are frozen: `assess` reads its inputs and never mutates them.
"""
from __future__ import annotations

from typing import Literal, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, populate_by_name=True)


# ---------------------------------------------------------------- mission context
class Document(Frozen):
    id: str
    title: str = ""
    text: str


class Risk(Frozen):
    id: str
    text: str
    polarity: Literal["negative", "positive"] = "negative"
    status: Literal["active", "retired"] = "active"


class MissionContext(Frozen):
    """What the analyst or organization gives the system to define the mission. Versioned."""
    version: str
    documents: tuple[Document, ...] = ()
    risks: tuple[Risk, ...] = ()

    def risk(self, risk_id: str) -> Risk | None:
        return next((r for r in self.risks if r.id == risk_id), None)

    @property
    def active_risks(self) -> tuple[Risk, ...]:
        return tuple(r for r in self.risks if r.status == "active")


# ---------------------------------------------------------------- trajectory elements
class SignalContent(Frozen):
    """What in an episode is relevant to a hypothesis. All fields optional."""
    actor: str | None = None
    behaviour: str | None = None
    target: str | None = None
    means: str | None = None
    time: str | None = None
    modifiers: tuple[str, ...] = ()
    entities: tuple[str, ...] = ()
    summary: str = ""

    @property
    def specificity(self) -> float:
        return 1.0 if self.target else (0.5 if self.entities else 0.2)


class Episode(Frozen):
    id: str
    text: str
    source: str = "unknown"
    credibility: float = Field(0.5, ge=0, le=1)
    occurred: str | tuple[str, str] | None = None


# ---------------------------------------------------------------- operational context
HypothesisStatus = Literal["proposed", "open", "supported", "rejected", "superseded"]   # superseded (v0.7): by its refinement
TrajectoryStatus = Literal["proposed", "confirmed", "rejected"]


class Hypothesis(Frozen):
    id: str
    version: int = 1
    risk_id: str
    claim: str
    entities: tuple[str, ...] = ()
    author: Literal["analyst", "system"] = "analyst"   # who created it (was `origin` before v3.3)
    role: Literal["primary", "baseline"] = "primary"
    is_lambda: bool = Field(False, alias="lambda")   # an analyst's intuition: raised without a reason (v0.5, spec §3.4)
    reason: str | None = None                  # why the analyst raised it, when they said
    status: HypothesisStatus = "open"
    baseline_of: tuple[str, ...] = ()          # for baselines: the primaries this one competes with
    refines: str | None = None                 # the held hypothesis whose mechanism this one corrects (v3.2)
    joins: tuple[str, ...] = ()                # the held hypotheses whose facts this one explains as one mechanism (v0.6, §5.2c)
    standing: float | None = None              # the last standing the layer reported for it, kept by the other layer, which
                                               # clears it when the status of attached evidence changes (v3.2); anchors `without`

    @model_validator(mode="after")
    def _lambda_default(self):
        """Unless set, an analyst's primary hypothesis given without a reason is an intuition (Lambda, spec §3.4)."""
        if "is_lambda" not in self.model_fields_set:
            object.__setattr__(self, "is_lambda", self.author == "analyst" and self.role == "primary" and not (self.reason or "").strip())
        return self


class StoredTrajectory(Frozen):
    """A trajectory the other layer kept, in the shape of AssessedTrajectory, with its status."""
    id: str
    version: int = 1
    episode_id: str
    occurred: str | None = None
    hypothesis_id: str
    risk_id: str
    role: Literal["primary", "baseline"] = "primary"
    signal: SignalContent = SignalContent()
    score: float = 0.0
    fit: float = 0.0
    reach: float = 0.0
    rationale: str = ""
    ordinary_outcome: str | None = None
    stance: Literal["supports", "weakens", "neutral"] = "supports"
    status: TrajectoryStatus = "proposed"
    lambda_signal: bool = False                # an analyst's intuition connected the episode to the hypothesis


class Observation(Frozen):
    """The original text of an episode that mattered to a risk. The baselines are updated from these, never from signal
    summaries: those were written with the hypotheses in view (v0.11, spec §5.3a)."""
    risk_id: str
    episode_id: str
    text: str
    occurred: str | None = None


class OperationalContext(Frozen):
    """What the system and analyst currently believe: hypotheses with relations, and every trajectory kept."""
    hypotheses: tuple[Hypothesis, ...] = ()
    trajectories: tuple[StoredTrajectory, ...] = ()
    observations: tuple[Observation, ...] = ()

    def hypothesis(self, hid: str) -> Hypothesis | None:
        return next((h for h in self.hypotheses if h.id == hid), None)

    def primaries(self, risk_id: str, *, include_rejected: bool = False) -> list[Hypothesis]:
        """The primary hypotheses under a risk. Superseded ones (replaced by their refinement, v0.7) are never held."""
        return [h for h in self.hypotheses if h.risk_id == risk_id and h.role == "primary" and h.status != "superseded"
                and (include_rejected or h.status != "rejected")]

    def ancestors(self, hid: str | None) -> list[Hypothesis]:
        """The hypotheses a refinement descends from, nearest first (a refinement inherits their evidence)."""
        out, seen = [], set()
        h = self.hypothesis(hid) if hid else None
        while h is not None and h.refines and h.refines not in seen and len(out) < 20:
            seen.add(h.refines)
            h = self.hypothesis(h.refines)
            if h is not None:
                out.append(h)
        return out

    def tip(self, hid: str | None) -> str | None:
        """A hypothesis's current form: its latest refinement still held, followed down the lineage (itself if none)."""
        cur, seen = hid, set()
        while cur and cur not in seen:
            seen.add(cur)
            kids = [x for x in self.hypotheses if x.refines == cur and x.role == "primary" and x.status != "rejected"]
            if not kids:
                return cur
            cur = kids[-1].id
        return cur

    def part(self, ref: str) -> str | None:
        """A joined part in its current form. Parts are ids; a part written by the same episode as the join is named by
        its claim until it is held (v0.9.1), then found by that claim."""
        if self.hypothesis(ref) is None:
            n = " ".join(ref.lower().split())
            ref = next((h.id for h in self.hypotheses if h.role == "primary" and " ".join(h.claim.lower().split()) == n), None)
        return self.tip(ref) if ref else None

    def sources(self, hid: str | None, *, refines: str | None = None, joins: tuple[str, ...] = ()) -> list[Hypothesis]:
        """Every hypothesis whose evidence this one may inherit (v0.9): its lineage and the hypotheses it joins, in their
        current form, with their own lineages and joins. Which of them it counts is `evidence`'s rule."""
        h = self.hypothesis(hid) if hid else None
        todo = [x for x in ([refines or (h.refines if h else None)] + [self.part(j) for j in (joins or (h.joins if h else ()))]) if x]
        out, seen = [], {hid} if hid else set()
        while todo and len(out) < 40:
            x = self.hypothesis(todo.pop(0))
            if x is None or x.id in seen:
                continue
            seen.add(x.id)
            out.append(x)
            todo += [y for y in [x.refines, *[self.part(j) for j in x.joins]] if y]
        return out

    def dependents(self, hid: str) -> list[Hypothesis]:
        """Held hypotheses that inherit from this one (refinements, joins, and theirs): an analyst decision on its
        evidence changes their standing too."""
        return [h for h in self.hypotheses if h.role == "primary" and h.id != hid and h.status not in ("rejected", "superseded")
                and any(s.id == hid for s in self.sources(h.id))]

    def evidence(self, hid: str | None, *, refines: str | None = None, joins: tuple[str, ...] = (),
                 _seen: frozenset = frozenset()) -> list[StoredTrajectory]:
        """The trajectories that count toward a hypothesis's standing, one per episode, its own last.
        - A refinement counts its parent's evidence (and so its whole lineage's, §5.2b).
        - A join counts the evidence of its WEAKEST part only (v0.9.1), besides its own links: a chain is no more credible
          than its least supported link, unless facts read against the chain itself support it. Counting every part's
          evidence (0.9.0) put each join above all its parts, and joins of joins above everything.
        Its own trajectory for an episode wins; among inherited ones the highest-scoring."""
        h = self.hypothesis(hid) if hid else None
        seen = _seen | ({hid} if hid else set())
        own = self.attached(hid) if hid else []
        parent = refines or (h.refines if h else None)
        parts = [self.part(j) for j in (joins or (h.joins if h else ()))]
        inherit = []
        if parent and parent not in seen and self.hypothesis(parent) is not None:
            inherit.append(parent)
        if parts and all(p is not None for p in parts):   # a part not held yet (written by this episode) has nothing: the weakest
            parts = [p for p in dict.fromkeys(parts) if p not in seen]
            if parts:
                inherit.append(min(parts, key=lambda p: self.hypothesis(p).standing or 0.0))
        mine, best = {t.episode_id for t in own}, {}
        for src in inherit:
            for t in self.evidence(src, _seen=seen):
                if t.episode_id not in mine and (t.episode_id not in best or t.score > best[t.episode_id].score):
                    best[t.episode_id] = t
        return list(best.values()) + list(own)

    def baselines_of(self, hid: str) -> list[Hypothesis]:
        return [h for h in self.hypotheses if h.role == "baseline" and hid in h.baseline_of and h.status != "rejected"]

    def baselines_for(self, risk_id: str) -> list[Hypothesis]:
        """The everyday explanations on file for a risk, those that explain most episodes first, then the newest; rejected
        ones included (they must not be written again)."""
        n = {}
        for t in self.trajectories:
            if t.role == "baseline" and t.fit >= 0.5:
                n.setdefault(t.hypothesis_id, set()).add(t.episode_id)
        mine = [h for h in self.hypotheses if h.role == "baseline" and h.risk_id == risk_id]
        return [h for _, h in sorted(enumerate(mine), key=lambda ih: (-len(n.get(ih[1].id, ())), -ih[0]))]

    def attached(self, hid: str) -> list[StoredTrajectory]:
        return [t for t in self.trajectories if t.hypothesis_id == hid and t.role == "primary"]

    def precedents(self, risk_id: str, k: int = 5) -> list[StoredTrajectory]:
        out = [t for t in self.trajectories if t.risk_id == risk_id and t.status == "confirmed" and t.role == "primary"]
        return out[-k:]


# ---------------------------------------------------------------- input
class SignalDraft(Frozen):
    """A signal the analyst wrote: content fields and/or a free-text note of what matters."""
    content: SignalContent | None = None
    note: str = ""

    @model_validator(mode="after")
    def _non_empty(self):
        if self.content is None and not self.note.strip():
            raise ValueError("a signal draft needs content or a note")
        return self


class HypothesisDraft(Frozen):
    claim: str


class NewBaseline(Frozen):
    """A baseline to add to a risk's: an everyday explanation written without sight of any hypothesis (v0.11, spec §5.3a)."""
    risk_id: str
    claim: str
    ordinary_outcome: str = ""


class TrajectoryInput(Frozen):
    """Exactly one episode; any of signal, hypothesis (stored id or draft) and risk (stored id).

    A signal always belongs to a hypothesis (v0.9.3, spec §3.4). `signal` given without a hypothesis is the analyst's remark on
    what matters in the episode; the layer finds or proposes the hypothesis and connects them, with its reasoning.
    `reason`: the analyst's explanation of why the episode matters for the hypothesis they gave. Without one, connecting the
    episode to a hypothesis is an intuition: its trajectory carries a Lambda signal.
    `lookback`: set by the other layer when it re-submits an earlier episode for a hypothesis; never an intuition."""
    episode: Episode
    signal: SignalDraft | None = None
    hypothesis: Union[str, HypothesisDraft, None] = None
    risk: str | None = None
    reason: str | None = None
    lookback: bool = False

    @property
    def intuition(self) -> bool:
        """The analyst connected this episode to a hypothesis without saying why (spec §3.4: Lambda)."""
        return self.hypothesis is not None and not self.lookback and not (self.reason or "").strip()

    @property
    def pattern(self) -> int:
        """The input pattern number of spec v3 section 4.2 (1–8)."""
        key = (self.signal is not None, self.hypothesis is not None, self.risk is not None)
        return {(False, False, False): 1, (True, False, False): 2, (False, True, False): 3, (False, False, True): 4,
                (True, True, False): 5, (True, False, True): 6, (False, True, True): 7, (True, True, True): 8}[key]


# ---------------------------------------------------------------- output
Origin = Literal["given", "predefined", "articulated"]   # where an element of a trajectory came from


class SignalOut(Frozen):
    content: SignalContent
    origin: Origin
    radar: str | None = None                   # the radar query that matched, when predefined


class HypothesisRef(Frozen):
    origin: Origin
    id: str | None = None                      # given (stored) or predefined
    version: int | None = None
    claim: str
    entities: tuple[str, ...] = ()
    match_confidence: float | None = None      # predefined only
    status: HypothesisStatus | None = None     # of the stored hypothesis, if any
    refines: str | None = None                 # articulated only: the held hypothesis whose mechanism this one corrects
    joins: tuple[str, ...] = ()                # articulated only: the held hypotheses whose facts it explains together (v0.6)


class RiskRef(Frozen):
    risk_id: str
    origin: Literal["given", "predefined"]


class AssessedTrajectory(Frozen):
    episode_id: str
    role: Literal["primary", "baseline"]
    signal: SignalOut
    hypothesis: HypothesisRef
    risk: RiskRef
    score: float
    reach: float
    fit: float
    missing: tuple[str, ...] = ()
    rationale: str | None = None
    ordinary_outcome: str | None = None
    stance: Literal["supports", "weakens", "neutral"] = "supports"   # weakens: counter-evidence; neutral: a given hypothesis the episode does not bear on
    # Lambda (spec §3.4, v0.5): what an analyst raised without a reason — an intuition. Never what the layer raised on its own
    # (that always comes with its reasoning), never a baseline.
    lambda_signal: bool = False                # the analyst connected this episode to the hypothesis without saying why
    lambda_hypothesis: bool = False            # the hypothesis is an analyst's intuition, or the layer's refinement of one


class StandingUse(Frozen):
    trajectory_id: str
    status: TrajectoryStatus | Literal["this"]
    weight: float


class Standing(Frozen):
    value: float
    without: float
    delta: float
    used: tuple[StandingUse, ...] = ()
    rationale: str | None = None


class AssessmentGroup(Frozen):
    target: AssessedTrajectory
    baselines: tuple[AssessedTrajectory, ...] = ()
    standing: Standing
    inconsistency: str | None = None


class LLMCallRecord(Frozen):
    task: str
    prompt_version: str
    model: str
    cached: bool
    ok: bool
    latency_ms: int
    tokens_in: int | None = None
    tokens_out: int | None = None
    retries: int = 0                           # validation failures sent back to the model before it answered


class Provenance(Frozen):
    implementation: str
    implementation_version: str
    models: tuple[str, ...]
    prompts: dict[str, str]
    mission_version: str
    operational_items: dict[str, int]          # id -> version of every hypothesis and trajectory read
    input_hash: str
    deterministic: bool
    calls: tuple[LLMCallRecord, ...] = ()


class Assessment(Frozen):
    groups: tuple[AssessmentGroup, ...]
    pattern: int
    new_baselines: tuple[NewBaseline, ...] = ()   # to add to the risks' baselines, whether or not a hypothesis was supported (v0.11)
    asks_assessor: bool = False                   # the text asks its assessor for something: show the analyst (v0.13.1)
    relevant_to: tuple[str, ...] = ()             # the risks the episode matters to: keep it as an Observation of each (v0.11)
    provenance: Provenance

    def group_for(self, hypothesis_id: str) -> AssessmentGroup | None:
        return next((g for g in self.groups if g.target.hypothesis.id == hypothesis_id), None)
