"""The new foundation of Mistabra: the ontology (docs/ontology.md), beside the engine that `mistabra.core` still runs on.

    from mistabra.ontology import Journal
    j = Journal("case.sqlite")

- types: the four entities and three relationships
- combine: how signals combine into strength
- state: the current state and what is derived from it (working or baseline, trajectories, a hypothesis beside its baselines)
- journal: the events the state is made of; audit trail and playback
- visibility: what each action may see
- assess: how much observations support or weaken hypotheses. The only part so far that calls a model.
"""
from .assess import Assessed, Signal, assess_support, record
from .combine import Thresholds, effective, strength
from .journal import MISTABRA, Event, Journal, NotAllowed, apply
from .state import Comparison, Side, State, Trajectory
from .types import Conflict, Context, Document, Hypothesis, LeadsTo, Observation, Replacement, Risk, Support
from .visibility import ACTIONS, Action, View, view

__all__ = ["Assessed", "Signal", "assess_support", "record", "Thresholds", "effective", "strength", "MISTABRA", "Event", "Journal", "NotAllowed", "apply", "Comparison", "Side", "State",
           "Trajectory", "Conflict", "Context", "Document", "Hypothesis", "LeadsTo", "Observation", "Replacement", "Risk", "Support",
           "ACTIONS", "Action", "View", "view"]
