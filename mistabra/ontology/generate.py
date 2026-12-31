"""Generate hypotheses (docs/ontology.md): baselines, written without sight of the working hypotheses, and working hypotheses, written
without sight of the baselines. Neither step decides what a hypothesis is: that follows from its link to the risk (link.py). A
hypothesis from the baseline step that turns out to lead to the risk becomes a working one, reached independently.

    drafts = generate_baselines(gw, st, "spoil", new=("O7",)) if needs_baseline(st, "spoil", "O7") else ()
    drafts += generate_working(gw, st, "spoil", new=("O7",))
    kept, again = without_repeats(gw, st, drafts)
"""
from __future__ import annotations

import re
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
    alternatives: list[str] = Field(default_factory=list, description="the separate causes, if `text` leaves open which of several it is; else empty")


class WorkingsOut(Out):
    hypotheses: list[WorkingOut]


BASELINES = Prompt("hypotheses.everyday", "5",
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
    "- says nothing about how it ended ('for a moment', 'until it was put right'): that belongs in ordinary_outcome;\n"
    "- is not a cause that would itself bring the outcome about, make it more likely, or explain how it came about. Such a cause belongs "
    "elsewhere;\n"
    "- where it honestly can, also explains earlier observations. Never stretch it for that.\n"
    "ordinary_outcome: how it ordinarily ends, a few words.\n"
    "If an event has no honest explanation of this kind, return an empty list.\n"
    "Schema: {\"observed\":\"event\"|\"reassuring\"|\"outcome\",\"hypotheses\":[{\"worry\":str,\"text\":str,\"ordinary_outcome\":str}]}", BaselinesOut, "reasoning")

WORKING = Prompt("hypotheses.working", "3",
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
    "First the reasoning, then the text, then `alternatives`: if the text leaves open which of several causes it is ('a leak or a blocked "
    "drain'), those causes; otherwise an empty list. A text that needs this list is too vague: write one of the causes instead.\n"
    "Schema: {\"hypotheses\":[{\"reasoning\":str,\"text\":str,\"alternatives\":[str]}]}", WorkingsOut, "reasoning")


class PairOut(Out):
    new: str
    other: str
    only_new: list[str] = Field(description="what matters in `new` and is missing from `other`, a few words each")
    only_other: list[str] = Field(description="what matters in `other` and is missing from `new`, or stands there differently, a few words each")
    relation: Literal["same", "new_contains_other", "other_contains_new", "different"]


class PairsOut(Out):
    pairs: list[PairOut]


COMPARE = Prompt("hypotheses.compare", "2",
    "You compare statements by what they claim, not by how they are worded. " + MATERIAL + " Output only valid JSON.",
    "Compare each entry of `new` with the entries of `others`, and with the other entries of `new`. Give an entry in `pairs` only where the two "
    "are about the same act, fault or event; leave the other pairs out. But always give one for each id in `required`, whatever it says. Use the "
    "ids as given.\n"
    "What matters in a statement: who, the act or fault, its object, its aim, each step of the chain, and how it goes on. What does not matter: "
    "wording, adjectives, how long or how often, and a time, place, number or name that is given more or less exactly while nothing contradicts "
    "it.\n"
    "For each pair, in this order:\n"
    "only_new: what matters in `new` and is missing from `other`. only_other: what matters in `other` and is missing from `new`, or stands there "
    "differently. Empty lists if there is nothing.\n"
    "relation:\n"
    "- same: nothing that matters differs;\n"
    "- new_contains_other: `new` has all that matters in `other`, and more: further steps, the person behind it, how it works. ('The gardener "
    "leaves the tap on at night, which floods the path and undermines the shed' contains 'the garden tap is left on after dark' and 'the path "
    "is under water');\n"
    "- other_contains_new: the other way round;\n"
    "- different: they name different persons, objects, acts or aims, one ends well and the other badly, or each has a step that the other "
    "lacks. ('A boy climbs the wall to fetch his ball' and 'a boy climbs the wall to steal pears'; 'the path floods for a moment and dries' "
    "and 'the path stays flooded').\n"
    "A similar topic, method or aim alone is different. Schema: {\"pairs\":[{\"new\":str,\"other\":str,\"only_new\":[str],\"only_other\":[str],"
    "\"relation\":\"same\"|\"new_contains_other\"|\"other_contains_new\"|\"different\"}]}", PairsOut, "reasoning")


# ---------------------------------------------------------------- offline stand-ins: they show the flow and measure nothing
register_fake(BASELINES.id, lambda d: {"observed": "event", "hypotheses": [
    {"worry": "words in common with the risk", "text": f"A usual routine explains this: {o['text'][:60].rstrip('.')}", "ordinary_outcome": "nothing follows"} for o in d["new_observations"][:1]]})
register_fake(WORKING.id, lambda d: {"hypotheses": [
    {"reasoning": "words in common with the risk", "text": t} for t in [claim_for(d["new_observations"][0]["text"], d["risk"]["text"])]
    if t not in {h["text"] for h in d["hypotheses"]}]})
register_fake(COMPARE.id, lambda d: {"pairs": []})


@dataclass(frozen=True)
class Draft:
    text: str
    why: str                               # goes into the journal with the hypothesis
    independent: bool                      # written without sight of the working hypotheses
    revives: tuple[str, ...] = ()          # rejected hypotheses of which it says all that matters, and more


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
    return tuple(Draft(v.told(h.text), v.told(h.reasoning), False) for h in out.hypotheses[:MOST]
                 if not (len(h.alternatives) > 1 and " or " in h.text))         # 'X or Y' fits nearly everything and so beats each of them


def _plain(text: str) -> str:
    return " ".join(text.lower().rstrip(" .").split())


ABOUT_ITSELF = re.compile(r"\bhypothes[ie]s\b", re.I)        # 'No new hypothesis is needed because ...': an answer about the task, not a cause


def compare(gw, st: State, drafts: list[Draft], required: tuple[str, ...] = (), *, recorder=None) -> dict[tuple[int, str | int], tuple[bool, bool]]:
    """How the drafts relate to the existing hypotheses and to each other: {(draft, hypothesis or other draft): (the first says all that
    matters in the second, and the other way round)}. A pair that is not there has nothing in common. The answer always covers what a person
    rejected: that it comes back inside a longer draft must not depend on whether the model happens to mention it."""
    required = tuple(dict.fromkeys((*required, *(h.id for h in st.hypotheses.values() if h.status == "rejected"))))
    ids = {f"h{n}": h.id for n, h in enumerate(sorted(st.hypotheses.values(), key=lambda h: _plain(h.text)), 1)}
    back = {h: k for k, h in ids.items()}
    out = gw.call(COMPARE.id, {"new": [{"id": f"n{k}", "text": d.text} for k, d in enumerate(drafts, 1)],
                               "others": [{"id": k, "text": st.hypotheses[h].text} for k, h in ids.items()],
                               "required": [back[h] for h in required]}, prompt=COMPARE, recorder=recorder)
    pos = {d.text: k for k, d in enumerate(drafts)} | {f"n{k}": k - 1 for k in range(1, len(drafts) + 1)}      # some models answer with the text
    ids |= {h.text: h.id for h in st.hypotheses.values()}
    found: dict[tuple[int, str | int], tuple[bool, bool]] = {}
    for p in out.pairs:
        a, b = pos.get(p.new.strip()), ids.get(p.other.strip(), pos.get(p.other.strip()))
        if a is not None and b is not None and a != b:
            # called the same, but something was listed that only one of them says: then it is not a repeat
            found.setdefault((a, b), (p.relation == "new_contains_other" or p.relation == "same" and not p.only_other,
                                      p.relation == "other_contains_new" or p.relation == "same" and not p.only_new))
    return found


def revived(st: State, found: dict[tuple[int, str | int], tuple[bool, bool]], draft: int, text: str) -> tuple[str, ...]:
    """The rejected hypotheses that a draft contains: if they are wrong, so is the draft. Found by the comparison, or word for word."""
    return tuple(sorted(h.id for h in st.hypotheses.values() if h.status == "rejected"
                        and (found.get((draft, h.id), (False, False))[0] or f" {_plain(h.text)} " in f" {_plain(text)} ")))


def repeats(st: State, d: Draft, h: str) -> bool:
    """May a draft count as a repeat of this hypothesis at all? Not if the working step wrote the draft and the baseline step wrote the
    hypothesis, and that has no effect on any risk: then the two differ in the one thing that matters, how it ends."""
    x = st.hypotheses[h]
    return d.independent or not x.independent or any(st.kind(h, r) != "baseline" for r in st.risks)


def without_repeats(gw, st: State, drafts: tuple[Draft, ...], *, recorder=None) -> tuple[tuple[Draft, ...], tuple[Again, ...]]:
    """The drafts that say something new, and those that repeat an existing hypothesis: each says everything the other says. A rejected one
    counts as existing: it does not come back. A draft that contains a rejected one and says more is marked with it. If the two steps wrote the same thing, one draft is left, and it counts as reached
    independently."""
    kept: list[Draft] = []
    again: list[Again] = []
    known = {_plain(h.text): h.id for h in st.hypotheses.values()}
    for d in drafts:
        twin = next((k for k, x in enumerate(kept) if _plain(x.text) == _plain(d.text)), None)
        if ABOUT_ITSELF.search(d.text):
            continue
        if _plain(d.text) in known:
            again.append(Again(known[_plain(d.text)], d))
        elif twin is not None:
            kept[twin] = replace(kept[twin], independent=kept[twin].independent or d.independent)
        else:
            kept.append(d)
    if not kept or len(kept) + len(st.hypotheses) < 2:
        return tuple(kept), tuple(again)
    found = compare(gw, st, kept, recorder=recorder)
    kept = [replace(d, revives=revived(st, found, k, d.text)) for k, d in enumerate(kept)]
    same = [k for k, v in found.items() if v == (True, True)]
    gone: set[int] = set()
    for a, h in same:                      # first what repeats an existing hypothesis, then what repeats another draft
        if isinstance(h, str) and a not in gone and repeats(st, kept[a], h):
            gone.add(a)
            again.append(Again(h, kept[a]))
    for a, b in same:
        if isinstance(b, int) and not {a, b} & gone:
            keep, drop = min(a, b), max(a, b)
            kept[keep] = replace(kept[keep], independent=kept[keep].independent or kept[drop].independent,
                                 revives=tuple(sorted({*kept[keep].revives, *kept[drop].revives})))
            gone.add(drop)
    return tuple(d for k, d in enumerate(kept) if k not in gone), tuple(again)
