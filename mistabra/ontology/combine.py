"""How signals combine into the strength of a hypothesis. Plain arithmetic: no model call, no other hypothesis involved.

- Supporting signals build on each other; each weakening one then takes away a share. Never a sum, never an average: one signal
  that rules a hypothesis out is not outvoted by several mild ones that fit it.
- A signal from a group of observations stands for its members: an observation counts once.
- A signal below `signal_floor` is shown but does not add up.
- Nobody reviewed it: it counts at `proposed_weight`. The analyst rejected it: not at all. The credibility of its source scales it.
- The result does not depend on the order in which signals arrived.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from math import prod

from pydantic import Field

from .types import Frozen, Support


class Thresholds(Frozen):
    """Every number the ontology layer uses. Kept in the journal, so an earlier state is shown with the numbers of its time.
    From `Settings.thresholds()`, or the MISTABRA_* variables named after them."""
    signal_floor: float = Field(0.2, ge=0, le=1)       # a signal weaker than this (either sign) does not add up
    baseline_band: float = Field(0.2, ge=0, le=1)      # leads_to weaker than this (either sign): no effect on the risk, a baseline
    stands_out_margin: float = Field(0.2, ge=0, le=1)  # how much stronger than the best baseline a hypothesis must be to stand out
    proposed_weight: float = Field(0.5, ge=0, le=1)    # weight of a signal nobody has reviewed; confirmed = 1
    unconfirmed_cap: float = Field(0.8, ge=0, le=1)    # ceiling while no supporting signal is confirmed
    credibility_floor: float = Field(0.7, ge=0, le=1)  # weight left to a source with credibility 0


def effective(signals: Iterable[Support]) -> list[Support]:
    """The signals of ONE hypothesis that speak for it: rejected ones left out, and those from a group in place of
    their members. If two groups share an observation, the stronger wins, then the larger, then the first by name, so that no
    observation counts twice, a decisive group is not pushed out by a vaguer one, and the answer is the same in any order."""
    live = {s.key: s for s in signals if s.status != "rejected"}.values()
    taken: set[str] = set()
    out = []
    for s in sorted((s for s in live if s.from_group), key=lambda s: (-abs(s.value), -len(s.observations), s.observations)):
        if not taken & set(s.observations):
            taken |= set(s.observations)
            out.append(s)
    out += [s for s in live if not s.from_group and s.observations[0] not in taken]
    return sorted(out, key=lambda s: s.observations)


def counts(s: Support, t: Thresholds) -> bool:
    return s.value != 0 and abs(s.value) >= t.signal_floor


def weight(s: Support, credibility: Mapping[str, float], t: Thresholds) -> float:
    """A group is as credible as its least credible member."""
    c = min((credibility.get(o, 0.5) for o in s.observations), default=0.5)
    return (1.0 if s.status == "confirmed" else t.proposed_weight) * (t.credibility_floor + (1 - t.credibility_floor) * c)


def strength(signals: Iterable[Support], credibility: Mapping[str, float], t: Thresholds) -> float:
    """0-1: how well one hypothesis is supported by everything known. An ordered strength, not a probability."""
    used = [s for s in effective(signals) if counts(s, t)]
    up = 1 - prod(1 - weight(s, credibility, t) * s.value for s in used if s.value > 0)
    if not any(s.status == "confirmed" and s.value > 0 for s in used):
        up = min(up, t.unconfirmed_cap)
    left = prod(1 - weight(s, credibility, t) * s.value ** 2 for s in used if s.value < 0)   # squared: a mild doubt costs little
    return round(up * left, 6)
