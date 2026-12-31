"""The ontology of Mistabra (docs/ontology.md): four entities, three relationships, and one proposed change.

Entities: Context, Risk, Observation, Hypothesis. Relationships: Support (the signal), LeadsTo, Conflict.
Nothing here says whether a hypothesis is a baseline or what a trajectory is: both are derived (see state.py).
All models are frozen: a change is always an event (journal.py), never an edit in place.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


Status = Literal["proposed", "confirmed", "rejected"]


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# ---------------------------------------------------------------- entities
class Document(Frozen):
    id: str
    title: str = ""
    text: str


class Context(Frozen):
    """Mission, rules, background and assumptions. Never treated as an observation."""
    version: str = "0"
    documents: tuple[Document, ...] = ()


class Risk(Frozen):
    """An outcome to prevent (risk) or to achieve (objective), worded as the outcome itself."""
    id: str
    text: str
    kind: Literal["risk", "objective"] = "risk"
    active: bool = True


class Observation(Frozen):
    id: str
    text: str
    source: str = "unknown"
    credibility: float = Field(0.5, ge=0, le=1)
    occurred: str | None = None


class Hypothesis(Frozen):
    """One possible cause or mechanism, true or false."""
    id: str
    text: str
    version: int = 1                       # goes up when it is reworded: signals given to an older wording no longer count
    author: str = "mistabra"               # "mistabra", or the analyst's name
    reason: str | None = None              # the analyst's reason, if they gave one
    is_lambda: bool = False                # an analyst's intuition; the mark stays when reasoning is added later
    independent: bool = False              # generated (also) without sight of the working hypotheses
    revives: tuple[str, ...] = ()          # rejected hypotheses that this one contains: it waits until a person lets it in
    let_in: bool = False                   # a person did
    status: Status = "proposed"


# ---------------------------------------------------------------- relationships
class Support(Frozen):
    """The signal: one or more observations support (+) or weaken (-) a hypothesis. 0 means checked, no effect."""
    observations: tuple[str, ...] = Field(min_length=1)
    hypothesis: str
    value: float = Field(ge=-1, le=1)
    version: int = 1                       # the wording of the hypothesis it was given to
    reasoning: str = ""
    author: str = "mistabra"
    is_lambda: bool = False                # the analyst linked them without saying why
    status: Status = "proposed"

    @field_validator("observations")
    @classmethod
    def _a_set(cls, v):
        return tuple(sorted(set(v)))

    @property
    def from_group(self) -> bool:
        return len(self.observations) > 1

    @property
    def key(self) -> tuple:
        return self.hypothesis, self.observations


class LeadsTo(Frozen):
    """The effect on the risk or objective if the hypothesis is true. Says nothing about whether it is true."""
    hypothesis: str
    risk: str
    value: float = Field(ge=-1, le=1)
    version: int = 1
    reasoning: str = ""
    author: str = "mistabra"
    status: Status = "proposed"

    @property
    def key(self) -> tuple:
        return self.hypothesis, self.risk


class Conflict(Frozen):
    """A hypothesis conflicts with something in the context. A warning: it never changes a strength."""
    hypothesis: str
    context: str                           # what in the context it conflicts with
    version: int = 1
    reasoning: str = ""
    author: str = "mistabra"
    status: Status = "proposed"

    @property
    def key(self) -> tuple:
        return self.hypothesis, self.context


# ---------------------------------------------------------------- a proposed change (not a relationship)
class Replacement(Frozen):
    """A sharper or joined hypothesis is proposed in place of others. Once carried out, only history connects them."""
    new: str
    old: tuple[str, ...] = Field(min_length=1)
    reasoning: str = ""

    @field_validator("old")
    @classmethod
    def _a_set(cls, v):
        return tuple(sorted(set(v)))
