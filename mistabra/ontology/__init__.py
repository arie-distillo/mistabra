"""The new foundation of Mistabra: the ontology (docs/ontology.md), beside the engine that `mistabra.core` still runs on.

    from mistabra.ontology import Journal
    j = Journal("case.sqlite")

- types: the four entities and three relationships
- combine: how signals combine into strength
- state: the current state and what is derived from it (working or baseline, trajectories, a hypothesis beside its baselines)
- journal: the events the state is made of; audit trail and playback
- visibility: what each action may see
- assess: how much observations support or weaken hypotheses
- generate: baselines and working hypotheses, each written without sight of the other
- link: what a hypothesis would do to each risk, and whether it conflicts with the context
- develop: sharper and joined hypotheses, and what they replace
- observe: what happens when an observation arrives

assess, generate, link, develop and observe call a model; the rest never does.
"""
from .assess import Assessed, Signal, assess_support, record
from .combine import Thresholds, effective, strength
from .develop import develop, propose, settle
from .generate import Draft, generate_baselines, generate_working, needs_baseline, without_repeats
from .journal import MISTABRA, Event, Journal, NotAllowed, apply
from .link import check_context, link_to_risk
from .observe import observe, point_out, study
from .state import Comparison, Side, State, Trajectory
from .types import Conflict, Context, Document, Hypothesis, LeadsTo, Observation, Replacement, Risk, Support
from .visibility import ACTIONS, Action, View, view

__all__ = ["develop", "propose", "settle", "Draft", "generate_baselines", "generate_working", "needs_baseline", "without_repeats", "check_context", "link_to_risk", "observe", "point_out", "study",
           "Assessed", "Signal", "assess_support", "record", "Thresholds", "effective", "strength", "MISTABRA", "Event", "Journal", "NotAllowed", "apply", "Comparison", "Side", "State",
           "Trajectory", "Conflict", "Context", "Document", "Hypothesis", "LeadsTo", "Observation", "Replacement", "Risk", "Support",
           "ACTIONS", "Action", "View", "view"]
