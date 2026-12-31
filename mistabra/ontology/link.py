"""Link hypotheses to the risks, and check them against the context (docs/ontology.md).

`leads to` says what a hypothesis would do to a risk if it were true, from -1 to +1. It decides whether the hypothesis is a working one or
a baseline, and nothing else decides that. The step does not see the signals, so it cannot confuse "likely" with "matters", and it is not
told which step or person wrote what.

A conflict with the context is a warning to the analyst. It never changes a strength.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import Field

from ..core.llm.fake import overlap, register_fake
from ..core.llm.prompts import MATERIAL, Out, Prompt
from .journal import MISTABRA, Journal
from .state import State
from .visibility import view


class LinkOut(Out):
    hypothesis: str
    risk: str
    reasoning: str = Field(min_length=3, description="one or two sentences: the steps from the hypothesis, taken as true, to the outcome, or why there are none")
    value: float = Field(ge=-1, le=1)


class LinksOut(Out):
    links: list[LinkOut]


LINK = Prompt("risk.link", "3",
    "You judge what follows from a statement if it is true. You are not asked whether it is true. " + MATERIAL + " Output only valid JSON.",
    "For EVERY pair of an entry in `hypotheses` and an entry in `risks`: suppose the hypothesis is true. What does that do to the outcome the "
    "risk describes? `context` is background. The hypotheses come from different people, for different purposes; you are not told which.\n"
    "- The scale: +0.9 it brings the outcome about, or is the outcome already under way; +0.6 it makes the outcome clearly more likely; +0.3 it "
    "opens a way to it, but several other things must also happen; 0 the outcome is neither more nor less likely; -0.3 it closes "
    "one of several ways to the outcome; -0.6 most of them; -0.9 it prevents the outcome however it might come about. Use values in between.\n"
    "- `kind` objective means the outcome is wanted. The scale is the same: + helps to bring the outcome about.\n"
    "- Many hypotheses have no effect: 0. That is the value for an ordinary, harmless cause, even if it concerns the same place, people or "
    "equipment as the risk.\n"
    "- A harmless cause is not negative. Negative is only for what would itself act against the outcome: it removes a way to it, or guards "
    "against it. That a hypothesis would explain away a worrying report, or says that the outcome did not happen or that things stayed within "
    "limits, acts on nothing: 0.\n"
    "- Say nothing about how likely, plausible or well supported the hypothesis is. An unlikely one that would bring the outcome about gets a "
    "high value.\n"
    "- Every step must follow from the hypothesis, the context, or common knowledge. Do not add a further event to reach the outcome ('and if "
    "the alarm also failed').\n"
    "First the reasoning, then the value. Use the ids as given. Schema: {\"links\":[{\"hypothesis\":str,\"risk\":str,\"reasoning\":str,\"value\":-1..1}]}",
    LinksOut, "reasoning")


class ConflictOut(Out):
    hypothesis: str
    quote: str = Field(min_length=3, description="the words of the context it conflicts with, copied exactly")
    kind: Literal["fact", "rule", "record"] = Field(description="what the quoted words are")
    reasoning: str = Field(min_length=3, description="one sentence: why both cannot hold")


class ConflictsOut(Out):
    conflicts: list[ConflictOut]


CONTEXT = Prompt("context.check", "3",
    "You compare statements with background documents. " + MATERIAL + " Output only valid JSON.",
    "Does an entry of `hypotheses` contradict something `context` states? Report each contradiction once, with the words of the context it "
    "contradicts, copied exactly, and say what those words are:\n"
    "- fact: what exists or how something is built or composed (the mine has a single shaft; the tower has no windows). The hypothesis "
    "cannot be true unless the document is wrong;\n"
    "- rule: what should happen or usually happens: a rule, a limit, a permitted number, a plan, a schedule, a task somebody has, what a device does "
    "when it works (visitors sign in at the gate; the pump is tested monthly; the lift takes at most eight people; the siren sounds at noon). Rules get broken and habits change, so the hypothesis can still be true;\n"
    "- record: what happened, or did not happen, up to now (no accident in ten years). The hypothesis may be about something new.\n"
    "Not a contradiction at all: the context says nothing about it, or the hypothesis is only unusual or unproven. Often there is none; then "
    "return an empty list.\n"
    "Use the ids as given. Schema: {\"conflicts\":[{\"hypothesis\":str,\"quote\":str,\"kind\":\"fact\"|\"rule\"|\"record\",\"reasoning\":str}]}",
    ConflictsOut, "reasoning")


# offline stand-ins: they show the flow and measure nothing
register_fake(LINK.id, lambda d: {"links": [
    {"hypothesis": h["id"], "risk": r["id"], "reasoning": "words in common" if overlap(h["text"], r["text"]) else "nothing in common",
     "value": 0.6 if overlap(h["text"], r["text"]) else 0.0} for h in d["hypotheses"] for r in d["risks"]]})
register_fake(CONTEXT.id, lambda d: {"conflicts": []})


@dataclass(frozen=True)
class Link:
    hypothesis: str
    risk: str
    value: float
    reasoning: str
    version: int


@dataclass(frozen=True)
class Warned:
    hypothesis: str
    context: str
    reasoning: str
    version: int


def link_to_risk(gw, st: State, hypotheses: tuple[str, ...], *, recorder=None) -> tuple[Link, ...]:
    """What each hypothesis would do to each active risk. Pairs the model leaves out are asked for once more; then they stay unlinked."""
    risks = [r.id for r in st.risks.values() if r.active]
    want = tuple(h for h in hypotheses if h in st.hypotheses and st.hypotheses[h].status != "rejected")
    got: dict[tuple[str, str], Link] = {}
    todo = want
    for _ in range(2):
        if not todo or not risks:
            break
        v = view(st, "link_to_risk", hypotheses=todo)
        for x in gw.call(LINK.id, v.given, prompt=LINK, recorder=recorder).links:
            h, r = v.id(x.hypothesis), v.id(x.risk)
            if h in todo and r in risks and (h, r) not in got:
                got[h, r] = Link(h, r, round(x.value, 3), v.told(x.reasoning), st.hypotheses[h].version)
        todo = tuple(h for h in want if any((h, r) not in got for r in risks))
    return tuple(got.values())


def check_context(gw, st: State, hypotheses: tuple[str, ...], *, recorder=None) -> tuple[Warned, ...]:
    """Conflicts between hypotheses and the facts of the context. Left out: a broken rule or a first time, which a hypothesis may well be about,
    and a warning whose quote is not in the context, because nobody can check it."""
    want = tuple(h for h in hypotheses if h in st.hypotheses and st.hypotheses[h].status != "rejected")
    if not want or not st.context.documents:
        return ()
    v = view(st, "check_context", hypotheses=want)
    flat = lambda s: " ".join(s.lower().split()).strip(" .\"'“”")
    known = [flat(f"{d.title} {d.text}") for d in st.context.documents]
    out: dict[tuple[str, str], Warned] = {}
    for x in gw.call(CONTEXT.id, v.given, prompt=CONTEXT, recorder=recorder).conflicts:
        h, quote = v.id(x.hypothesis), flat(x.quote)
        if x.kind == "fact" and h in want and quote and any(quote in k for k in known):
            out.setdefault((h, quote), Warned(h, " ".join(x.quote.split()).strip(" \"'“”"), v.told(x.reasoning), st.hypotheses[h].version))
    return tuple(out.values())


def record_links(j: Journal, links: tuple[Link, ...], why: str = "") -> None:
    """Left out: what a person has reviewed meanwhile, and links for a hypothesis that was reworded, replaced or rejected."""
    for x in links:
        st = j.state
        h, old = st.hypotheses.get(x.hypothesis), st.leads.get((x.hypothesis, x.risk))
        if h is None or h.version != x.version or h.status == "rejected" or (old and old.version == h.version and old.status != "proposed"):
            continue
        j.add("leads_to_set", by=MISTABRA, why=why, leads_to={"hypothesis": x.hypothesis, "risk": x.risk, "value": x.value, "reasoning": x.reasoning})


def record_conflicts(j: Journal, found: tuple[Warned, ...], why: str = "") -> None:
    for x in found:
        st = j.state
        h, old = st.hypotheses.get(x.hypothesis), st.conflicts.get((x.hypothesis, x.context))
        if h is None or h.version != x.version or h.status == "rejected" or (old and old.version == h.version and old.status != "proposed"):
            continue
        j.add("conflict_set", by=MISTABRA, why=why, conflict={"hypothesis": x.hypothesis, "context": x.context, "reasoning": x.reasoning})
