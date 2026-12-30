"""Generate hypotheses (docs/ontology.md): baselines, written without sight of the working hypotheses, and working hypotheses, written
without sight of the baselines. Neither step decides what a hypothesis is: that follows from its link to the risk (link.py). A
hypothesis from the baseline step that turns out to lead to the risk becomes a working one, reached independently.

    drafts = generate_baselines(gw, st, "spoil", new=("O7",)) if needs_baseline(st, "spoil", "O7") else ()
    drafts += generate_working(gw, st, "spoil", new=("O7",))
    kept, again = without_repeats(gw, st, drafts)
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

from pydantic import Field

from ..core.llm.fake import claim_for, register_fake
from ..core.llm.prompts import MATERIAL, Out, Prompt
from .state import State
from .visibility import view

MOST = 2                                   # hypotheses one step may add for one observation

ONE_CAUSE = (
    "- states ONE cause or mechanism, in one sentence that can be true or false. A chain of steps that lead to each other is one "
    "mechanism; 'X or Y', and a list, are not. No catch-all that would fit any report ('normal operations', 'human error', 'poor "
    "maintenance'), no judgment, no advice;\n"
    "- says what the cause is, never what it is not ('and not the lift', 'unlike the other shop');\n"
    "- would really produce what was observed, and agrees with every fact, time and figure given;\n"
    "- may conjecture how the facts connect, but names no person, object, place, time, quantity or motive that neither the observations nor "
    "the context give. It never refers to an observation by its id;\n"
    "- says something that no entry of `hypotheses` already says in other words.\n")


class BaselineOut(Out):
    worry: str = Field(min_length=3, description="what in the observation could matter to the risk")
    text: str = Field(min_length=8, description="one everyday cause, one sentence")
    ordinary_outcome: str = Field(min_length=2, description="how it ordinarily ends, a few words")


class BaselinesOut(Out):
    observed: Literal["event", "reassuring", "outcome"] = Field(description="what the new observation is")
    hypotheses: list[BaselineOut]


class WorkingOut(Out):
    reasoning: str = Field(min_length=8, description="from the observation, through the cause, to the risk: one or two sentences")
    text: str = Field(min_length=8, description="one cause or mechanism, one sentence")


class WorkingsOut(Out):
    hypotheses: list[WorkingOut]


BASELINES = Prompt("hypotheses.everyday", "4",
    "You know how everyday work, places and equipment behave, and you explain short reports about them. " + MATERIAL + " Output only valid JSON.",
    "You keep a list of everyday explanations. `risk` is an outcome somebody watches for (or, if its kind is objective, hopes for). "
    "`new_observations` are not yet explained by any entry in `hypotheses`, the list so far. `earlier_observations` came before. `context` is "
    "background.\n"
    "observed, first: what the new observation is.\n"
    "- event: something happened, was found, changed, was left undone or is expected, and it could be a step towards the risk;\n"
    "- reassuring: it reports that something is in order, passed a test, or worked as it should;\n"
    "- outcome: it reports the outcome itself, or who and what was affected by it and who and what was not.\n"
    "Only an event needs an everyday explanation. For the other two, return an empty list.\n"
    f"For an event, give at most {MOST} everyday explanations, the most likely first; one is often enough. For each, in this order:\n"
    "worry: what in the new observation could matter to the risk, in a few words.\n"
    "text: an ordinary cause of what was observed under which that worry has no ground. For 'the lift stopped twice on Monday morning', with "
    "the worry that it is failing: 'the lift is stopped for its weekly inspection on Monday mornings'. The text:\n" + ONE_CAUSE +
    "- is something specific and ordinary at work: a routine, a role, a schedule, a habit of the equipment, a usual quantity, a coincidence. "
    "Such a routine may be conjectured, without invented names, dates or figures;\n"
    "- says why the thing itself happened. It does not restate it ('the service issued a forecast'), or explain why somebody reported it. A "
    "mistake in a record or a reading is an explanation only when an observation gives a sign of one;\n"
    "- never mentions the outcome or the worry, not even to deny them: nothing like 'unrelated to any fault', 'within safe limits', 'harmless', "
    "'without consequences';\n"
    "- is not a cause that would itself bring the outcome about, make it more likely, or explain how it came about. Such a cause belongs "
    "elsewhere;\n"
    "- where it honestly can, also explains earlier observations. Never stretch it for that.\n"
    "ordinary_outcome: how it ordinarily ends, a few words.\n"
    "If an event has no honest explanation of this kind, return an empty list.\n"
    "Schema: {\"observed\":\"event\"|\"reassuring\"|\"outcome\",\"hypotheses\":[{\"worry\":str,\"text\":str,\"ordinary_outcome\":str}]}", BaselinesOut, "reasoning")

WORKING = Prompt("hypotheses.working", "2",
    "You are a careful analyst. You look for causes that others have not thought of yet, and you say plainly what is conjecture. " + MATERIAL
    + " Output only valid JSON.",
    "`risk` is an outcome to prevent (or, if its kind is objective, to achieve). `new_observations` just came in, after "
    "`earlier_observations`. `hypotheses` are the causes and mechanisms considered so far. `context` is background. Does the new observation, "
    "alone or with earlier ones, point to a cause or mechanism that would affect the risk and that no entry of `hypotheses` states? Give at "
    f"most {MOST}, best first. An early sign is worth a hypothesis before anything confirms it; but most new observations add none, because they "
    "fit an existing one or say nothing about a cause. Then return an empty list.\n"
    "Each one:\n" + ONE_CAUSE +
    "- if true, would make the risk more likely, or less likely;\n"
    "- says how the thing itself comes about, with the actors, systems, places and means the observations show: 'the night porter leaves the "
    "gate open for the bakery van', not 'security is weak';\n"
    "- is not a hypothesis about an investigation, a report or who is blamed;\n"
    "- is not a more detailed or combined version of an existing entry: that is done elsewhere.\n"
    "First the reasoning, then the text.\n"
    "Schema: {\"hypotheses\":[{\"reasoning\":str,\"text\":str}]}", WorkingsOut, "reasoning")


class SamePair(Out):
    new: str
    other: str
    reasoning: str = Field(min_length=3)


class SameOut(Out):
    same: list[SamePair]


SAME = Prompt("hypotheses.same", "1",
    "You compare statements by what they claim, not by how they are worded. " + MATERIAL + " Output only valid JSON.",
    "Which entries of `new` state the same cause, acting by the same route, as an entry of `others` or as another entry of `new`? Two entries "
    "are the same only if one cannot be true while the other is false. Not the same: a similar topic, the same outcome from another cause, or "
    "one that is narrower, broader, or contains the other as one step. For each pair: `new` is the id of the new entry, `other` the id of the "
    "entry it repeats. Usually there is none; then return an empty list.\n"
    "Schema: {\"same\":[{\"new\":str,\"other\":str,\"reasoning\":str}]}", SameOut, "reasoning")


# ---------------------------------------------------------------- offline stand-ins: they show the flow and measure nothing
register_fake(BASELINES.id, lambda d: {"observed": "event", "hypotheses": [
    {"worry": "words in common with the risk", "text": f"A usual routine explains this: {o['text'][:60].rstrip('.')}", "ordinary_outcome": "nothing follows"} for o in d["new_observations"][:1]]})
register_fake(WORKING.id, lambda d: {"hypotheses": [
    {"reasoning": "words in common with the risk", "text": t} for t in [claim_for(d["new_observations"][0]["text"], d["risk"]["text"])]
    if t not in {h["text"] for h in d["hypotheses"]}]})
register_fake(SAME.id, lambda d: {"same": []})


@dataclass(frozen=True)
class Draft:
    text: str
    why: str                               # goes into the journal with the hypothesis
    independent: bool                      # written without sight of the working hypotheses


@dataclass(frozen=True)
class Again:
    """A draft that repeats an existing hypothesis: not added again."""
    hypothesis: str
    draft: Draft


def needs_baseline(st: State, risk: str, observation: str) -> bool:
    """No baseline accounts for the observation yet: none supports it with at least `signal_floor`."""
    return not any(observation in st.side(h).accounts_for for h in st.of_kind(risk, "baseline"))


def generate_baselines(gw, st: State, risk: str, new: tuple[str, ...], *, recorder=None) -> tuple[Draft, ...]:
    v = view(st, "generate_baselines", risk=risk, new=tuple(new), earlier=gw.settings.max_earlier)
    out = gw.call(BASELINES.id, v.given, prompt=BASELINES, recorder=recorder)
    if out.observed != "event":            # good news and the outcome itself have nothing to explain away: what is written then only repeats them
        return ()
    return tuple(Draft(v.told(h.text), f"an everyday explanation of {', '.join(new)}; it ordinarily ends in: {h.ordinary_outcome.strip()}", True)
                 for h in out.hypotheses[:MOST])


def generate_working(gw, st: State, risk: str, new: tuple[str, ...], *, recorder=None) -> tuple[Draft, ...]:
    v = view(st, "generate_working", risk=risk, new=tuple(new), earlier=gw.settings.max_earlier)
    out = gw.call(WORKING.id, v.given, prompt=WORKING, recorder=recorder)
    return tuple(Draft(v.told(h.text), v.told(h.reasoning), False) for h in out.hypotheses[:MOST])


def _plain(text: str) -> str:
    return " ".join(text.lower().rstrip(" .").split())


def without_repeats(gw, st: State, drafts: tuple[Draft, ...], *, recorder=None) -> tuple[tuple[Draft, ...], tuple[Again, ...]]:
    """The drafts that say something new, and those that repeat an existing hypothesis. A rejected one counts as existing: it does not come
    back. If the two steps wrote the same thing, one draft is left, and it counts as reached independently."""
    kept: list[Draft] = []
    again: list[Again] = []
    known = {_plain(h.text): h.id for h in st.hypotheses.values()}
    for d in drafts:
        twin = next((k for k, x in enumerate(kept) if _plain(x.text) == _plain(d.text)), None)
        if _plain(d.text) in known:
            again.append(Again(known[_plain(d.text)], d))
        elif twin is not None:
            kept[twin] = replace(kept[twin], independent=kept[twin].independent or d.independent)
        else:
            kept.append(d)
    if not kept or len(kept) + len(st.hypotheses) < 2:
        return tuple(kept), tuple(again)
    ids = {f"h{n}": h.id for n, h in enumerate(sorted(st.hypotheses.values(), key=lambda h: _plain(h.text)), 1)}
    out = gw.call(SAME.id, {"new": [{"id": f"n{k}", "text": d.text} for k, d in enumerate(kept, 1)],
                            "others": [{"id": k, "text": st.hypotheses[h].text} for k, h in ids.items()]}, prompt=SAME, recorder=recorder)
    pos = {f"n{k}": k - 1 for k in range(1, len(kept) + 1)} | {d.text: k for k, d in enumerate(kept)}      # some models answer with the text
    ids |= {h.text: h.id for h in st.hypotheses.values()}
    gone: set[int] = set()
    for p in out.same:                     # first what repeats an existing hypothesis, then what repeats another draft
        k, h = pos.get(p.new.strip()), ids.get(p.other.strip())
        if k is not None and h is not None and k not in gone:
            gone.add(k)
            again.append(Again(h, kept[k]))
    for p in out.same:
        a, b = pos.get(p.new.strip()), pos.get(p.other.strip())
        if a is not None and b is not None and a != b and not {a, b} & gone:
            keep, drop = min(a, b), max(a, b)
            kept[keep] = replace(kept[keep], independent=kept[keep].independent or kept[drop].independent)
            gone.add(drop)
    return tuple(d for k, d in enumerate(kept) if k not in gone), tuple(again)
