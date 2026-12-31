"""The current state of the ontology, and everything that is derived from it rather than stored: whether a hypothesis is working or
baseline, trajectories, strength, and the comparison of a hypothesis with its baselines.

A State is immutable. It is only ever produced by applying events (journal.py), so any earlier state can be produced again.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

from .combine import Thresholds, counts, effective, strength
from .types import Conflict, Context, Hypothesis, LeadsTo, Observation, Replacement, Risk, Support


@dataclass(frozen=True)
class Trajectory:
    """The path from an observation (or a group) through a hypothesis to a risk."""
    signal: Support
    hypothesis: Hypothesis
    leads_to: LeadsTo


@dataclass(frozen=True)
class Side:
    """One hypothesis in a comparison."""
    hypothesis: str
    strength: float
    accounts_for: tuple[str, ...]          # the observations that support it
    weakened_by: tuple[str, ...]


@dataclass(frozen=True)
class Comparison:
    """A hypothesis beside its baselines. Two numbers, never one: a baseline does not lower the strength of a hypothesis."""
    risk: str
    target: Side
    best_baseline: Side | None
    causes: tuple[str, ...]                # the separate baselines it takes to account for what baselines can account for
    together: tuple[str, ...]              # the observations those baselines account for, all together
    only_target: tuple[str, ...]           # what sets the hypothesis apart: it accounts for these, no baseline does
    observations: int                      # observations that matter to this risk
    set_aside: int                         # observations judged irrelevant to it: selection favours working hypotheses
    label: str                             # stands out | not distinguished | a baseline does better | no baselines yet


@dataclass(frozen=True)
class State:
    context: Context = Context()
    thresholds: Thresholds = Thresholds()
    risks: dict[str, Risk] = field(default_factory=dict)
    observations: dict[str, Observation] = field(default_factory=dict)
    relevance: dict[tuple[str, str], bool] = field(default_factory=dict)      # (observation, risk)
    judged: frozenset[tuple[str, str]] = frozenset()                          # relevance decided by a person: Mistabra does not change it
    hypotheses: dict[str, Hypothesis] = field(default_factory=dict)           # those that exist now
    ids_used: frozenset[str] = frozenset()                                    # every id a hypothesis ever had: never given to another
    supports: dict[tuple, Support] = field(default_factory=dict)
    leads: dict[tuple, LeadsTo] = field(default_factory=dict)
    conflicts: dict[tuple, Conflict] = field(default_factory=dict)
    replacements: dict[str, Replacement] = field(default_factory=dict)        # open proposals, by the new hypothesis
    earlier_wording: tuple[Support, ...] = ()      # confirmed for a wording that changed: shown to the analyst, never counted

    def with_(self, **kw) -> "State":
        return replace(self, **kw)

    # ------------------------------------------------------------ signals and strength
    def signals(self, h: str) -> list[Support]:
        """Every signal of a hypothesis for its present wording, rejected and near-zero ones included."""
        v = self.hypotheses[h].version
        return [s for s in self.supports.values() if s.hypothesis == h and s.version == v]

    def strength(self, h: str) -> float:
        return strength(self.signals(h), {o.id: o.credibility for o in self.observations.values()}, self.thresholds)

    def unchecked(self, h: str) -> tuple[str, ...]:
        """Relevant observations not yet assessed against this hypothesis (0 means checked; nothing means not checked)."""
        seen = {o for s in self.signals(h) for o in s.observations}
        return tuple(o for o in self.observations if o not in seen and self.is_relevant(o))

    def is_relevant(self, o: str, risk: str | None = None) -> bool:
        return any(ok for (ob, r), ok in self.relevance.items() if ob == o and (risk is None or r == risk))

    def side(self, h: str, risk: str | None = None) -> Side:
        used = [s for s in effective(self.signals(h)) if counts(s, self.thresholds)]
        pick = lambda sign: tuple(sorted({o for s in used if s.value * sign > 0 for o in s.observations
                                          if risk is None or self.is_relevant(o, risk)}))
        return Side(h, self.strength(h), pick(1), pick(-1))

    # ------------------------------------------------------------ working or baseline: relative to a risk, never stored
    def effect(self, h: str, risk: str) -> LeadsTo | None:
        x = self.leads.get((h, risk))
        return x if x is not None and x.status != "rejected" and x.version == self.hypotheses[h].version else None

    def kind(self, h: str, risk: str) -> str:
        """working: it would affect the risk, for or against. baseline: it would not. unlinked: not assessed yet."""
        x = self.effect(h, risk)
        if x is None:
            return "unlinked"
        return "baseline" if x.value == 0 or abs(x.value) < self.thresholds.baseline_band else "working"

    def waits(self, h: str) -> bool:
        """It contains a hypothesis that a person rejected, and no person has let it in. It is assessed, so that they can judge it by what
        speaks for it, but takes no part in anything else: it is in no trajectory, and nothing is built on it."""
        x = self.hypotheses[h]
        return x.status == "proposed" and not x.let_in and any(o in self.hypotheses and self.hypotheses[o].status == "rejected" for o in x.revives)

    def of_kind(self, risk: str, kind: str) -> list[str]:
        return [h.id for h in self.hypotheses.values() if h.status != "rejected" and self.kind(h.id, risk) == kind and not self.waits(h.id)]

    def trajectories(self, risk: str) -> list[Trajectory]:
        return [Trajectory(s, self.hypotheses[h], self.effect(h, risk)) for h in self.of_kind(risk, "working")
                for s in effective(self.signals(h)) if counts(s, self.thresholds)]

    # ------------------------------------------------------------ a hypothesis beside its baselines
    def compare(self, h: str, risk: str) -> Comparison:
        me = self.side(h, risk)
        rivals = [self.side(b, risk) for b in self.of_kind(risk, "baseline") if b != h]
        best = min(rivals, key=lambda s: (-s.strength, -len(s.accounts_for), s.hypothesis), default=None)
        together = {o for b in rivals for o in b.accounts_for}
        left, causes = set(together), []
        while left:       # the fewest separate causes, taken greedily: the one that accounts for most of what is left
            b = min(rivals, key=lambda s: (-len(left & set(s.accounts_for)), -s.strength, s.hypothesis))
            causes.append(b.hypothesis)
            left -= set(b.accounts_for)
        gap = me.strength - best.strength if best else 0.0
        m = self.thresholds.stands_out_margin
        label = ("no baselines yet" if best is None else "stands out" if gap > 0 and gap >= m - 1e-9
                 else "a baseline does better" if gap < 0 and -gap >= m - 1e-9 else "not distinguished")
        judged = [ok for (_, r), ok in self.relevance.items() if r == risk]
        return Comparison(risk=risk, target=me, best_baseline=best, causes=tuple(causes), together=tuple(sorted(together)),
                          only_target=tuple(sorted(set(me.accounts_for) - together)), observations=sum(judged),
                          set_aside=len(judged) - sum(judged), label=label)

    # ------------------------------------------------------------ replacing hypotheses
    def covered(self, old: str, new: str) -> bool:
        """The new hypothesis may take the place of an old one only if every observation that supports the old also supports it."""
        return set(self.side(old).accounts_for) <= set(self.side(new).accounts_for)

    def needs_approval(self, h: str) -> bool:
        """An analyst's hypothesis, or one whose status or signals an analyst confirmed, is never replaced without them."""
        x = self.hypotheses[h]
        return x.author != "mistabra" or x.status == "confirmed" or any(s.status == "confirmed" for s in self.signals(h))
