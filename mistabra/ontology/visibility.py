"""What each action may see. One table (ACTIONS), and one function (view) that builds the input of an action from the state.

An action that must not see something cannot be asked not to look: its input simply does not contain it. `view` builds each input from
nothing, so that forgetting to hide something is not possible by default. Real ids are replaced by neutral ones (o1, h1), because an id
or its place in a list can give away what a hypothesis is.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from .combine import counts, effective
from .state import State


@dataclass(frozen=True)
class Action:
    title: str
    when: str
    reads: frozenset[str]
    writes: str
    must_not_see: frozenset[str] = frozenset()


def _a(title, when, reads, writes, hidden=""):
    return Action(title, when, frozenset(reads.split()), writes, frozenset(hidden.split()))


# context, risk, observations, working, baselines, supports, leads_to: what the words stand for in docs/ontology.md.
# type: which hypotheses are working and which are baselines. analyst: who raised or reviewed something, and their remarks.
ACTIONS: dict[str, Action] = {
    "derive_risks": _a("Derive risks", "the context is new or changed", "context", "risk"),
    "select": _a("Select relevant observations", "an observation arrives", "context risk observations working", "relevant or not", "analyst"),
    "select_again": _a("Look again at observations set aside", "a hypothesis is new or changed", "observations working baselines", "relevant or not",
                       "risk leads_to supports type analyst"),
    "generate_baselines": _a("Generate baseline hypotheses", "an observation is relevant and no baseline accounts for it",
                             "context risk observations baselines", "hypothesis", "working supports leads_to analyst"),
    "generate_working": _a("Generate working hypotheses", "an observation is relevant", "context risk observations working", "hypothesis",
                           "baselines analyst"),
    "link_to_risk": _a("Link to risk", "a hypothesis is new or changed", "context risk working baselines", "leads_to", "supports type analyst"),
    "check_context": _a("Check against context", "a hypothesis or the context is new or changed", "context working baselines", "conflicts with",
                        "type analyst"),
    "assess_support": _a("Assess support", "an observation is relevant, or a hypothesis is new or changed",
                         "context observations working baselines", "supports", "risk leads_to supports type analyst"),
    "refine_or_join": _a("Refine or join", "several observations support the same or related hypotheses",
                         "context risk observations working supports", "a proposed replacement", "baselines analyst"),
}


@dataclass(frozen=True)
class View:
    """`given` is what the action sees. `names` turns its neutral ids back into the real ones; it is never shown to the action."""
    given: dict
    names: dict[str, str]

    def id(self, answer: str) -> str | None:
        """The real id for what the model answered: a neutral id, or, as some models do, the text itself."""
        x = answer.strip()
        if x in self.names:
            return self.names[x]
        same = [i["id"] for key in ("hypotheses", "risks", "new_observations", "earlier_observations") for i in self.given.get(key, ())
                if i["text"].strip() == x]
        return self.names[same[0]] if len(same) == 1 else None

    def told(self, text: str) -> str:
        """The text with the real ids. What is kept for people names things as the journal does."""
        return re.sub(r"\b[ohr]\d+\b", lambda m: self.names.get(m[0], m[0]), text.strip())


def _anyhow(texts: dict[str, str], reverse: bool = False) -> list[str]:
    """An order that says nothing: it depends on the wording alone, not on who, when, or which type."""
    return sorted(texts, key=lambda i: hashlib.sha256(texts[i].encode()).hexdigest(), reverse=reverse)


def view(st: State, action: str, *, risk: str | None = None, new: tuple[str, ...] = (), hypotheses: tuple[str, ...] | None = None,
         reverse: bool = False, earlier: int | None = None) -> View:
    """The input of one action. `new`: the observations it is about. `hypotheses`: only these (default: all it may see).
    `reverse`: the same list the other way round, to find out how much its order matters.
    `earlier`: at most this many observations besides the new ones, the most recent."""
    a = ACTIONS[action]
    if "risk" in a.reads and action != "link_to_risk" and risk is None:
        raise ValueError(f"{action} is about one risk")
    names: dict[str, str] = {}
    given: dict = {}
    if "context" in a.reads:
        given["context"] = [{"title": d.title or "", "text": d.text} for d in st.context.documents]
    if action == "link_to_risk":
        for n, r in enumerate((r for r in st.risks.values() if r.active), 1):
            names[f"r{n}"] = r.id
        given["risks"] = [{"id": k, "text": st.risks[v].text, "kind": st.risks[v].kind} for k, v in names.items()]
    elif "risk" in a.reads:
        given["risk"] = {"text": st.risks[risk].text, "kind": st.risks[risk].kind}
    if "observations" in a.reads:
        shown = list(new) if action == "select" else [o for o in st.observations if o in new or st.is_relevant(o, risk)]
        if earlier is not None:
            old = [o for o in shown if o not in new]
            drop = set(old[:max(0, len(old) - earlier)])
            shown = [o for o in shown if o not in drop]
        given["observations"] = []
        for n, o in enumerate(shown, 1):
            names[f"o{n}"] = o
            x = st.observations[o]
            given["observations"].append({"id": f"o{n}", "text": x.text, "source": x.source, "occurred": x.occurred, **({"new": True} if o in new else {})})
        if new and action != "select":
            # apart, not marked in one list: a small model does not notice a mark, and assesses everything it sees
            seen = given.pop("observations")
            given["earlier_observations"] = [x for x in seen if "new" not in x]
            given["new_observations"] = [{k: v for k, v in x.items() if k != "new"} for x in seen if "new" in x]
    back = {v: k for k, v in names.items()}
    alive = {h.id: h.text for h in st.hypotheses.values() if h.status != "rejected"}
    held = {h for h in alive if st.waits(h)}
    if action in ("select", "generate_working", "refine_or_join"):
        alive = {h: t for h, t in alive.items() if st.kind(h, risk) == "working" and h not in held}
    elif action == "generate_baselines":
        alive = {h: t for h, t in alive.items() if st.kind(h, risk) == "baseline" and h not in held}
    if hypotheses is not None:
        alive = {h: t for h, t in alive.items() if h in hypotheses}
    if a.reads & {"working", "baselines"}:
        given["hypotheses"] = []
        for n, h in enumerate(_anyhow(alive, reverse), 1):
            names[f"h{n}"] = h
            item = {"id": f"h{n}", "text": alive[h]}
            if "supports" in a.reads:
                item["supported_by"] = [{"observations": [back[o] for o in s.observations if o in back], "value": s.value, "reasoning": s.reasoning}
                                        for s in effective(st.signals(h)) if counts(s, st.thresholds) and any(o in back for o in s.observations)]
            given["hypotheses"].append(item)
    return View(given, names)
