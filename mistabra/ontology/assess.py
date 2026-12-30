"""Assess support: how much observations speak for or against hypotheses (docs/ontology.md, "Assess support").

One question covers both cases: a new observation against every hypothesis, and a new or reworded hypothesis against every earlier
observation. The answer gives each pair a value from -1 to +1 with its reasoning, and names the groups of observations that show more, or
less, together than apart.

The step does not know what the risk is, which hypotheses are baselines, who raised them, or what was assessed before: its input is built
by `visibility.view`, which leaves all that out.

    found = assess_support(gateway, journal.state, new=("O7",))
    record(journal, found)
"""
from __future__ import annotations

from dataclasses import dataclass

from pydantic import Field

from ..core.llm.base import LLMOutputError
from ..core.llm.fake import fit_of, register_fake
from ..core.llm.prompts import MATERIAL, Out, Prompt
from .journal import MISTABRA, Journal
from .state import State
from .visibility import view


class PairOut(Out):
    hypothesis: str
    observation: str
    reasoning: str = Field(min_length=3, description="one or two sentences: what in the observation speaks for or against it, or why nothing does")
    value: float = Field(ge=-1, le=1)


class GroupOut(Out):
    hypothesis: str
    observations: list[str] = Field(min_length=2, description="ids, at least one of them new")
    reasoning: str = Field(min_length=3, description="the step from these observations together to the value")
    value: float = Field(ge=-1, le=1)


class SupportOut(Out):
    together: list[GroupOut]             # first: a step that needs several observations is looked for before each one gets its own value
    alone: list[PairOut]


SCALE = ("The scale: +0.9 the observation states it, or can hardly be read otherwise; +0.6 specific details point to it; +0.3 something points "
         "to it, or it supplies a condition the hypothesis needs, while a main part stays open; 0 it makes the hypothesis neither more nor "
         "less likely; -0.3 it cuts against a part of it; -0.6 it makes it clearly less likely; -1 if the observation is correct, the "
         "hypothesis cannot be true as worded. Use values in between.")

SUPPORT = Prompt("support.assess", "3",
    "You assess how observations bear on hypotheses. The hypotheses come from different people. You are not told who, nor what any of them is "
    "for, and you do not guess. " + MATERIAL + " Output only valid JSON.",
    "Assess what `new_observations` show about every hypothesis in `hypotheses`. `earlier_observations` were assessed before: use them only "
    "in groups with a new one, and give them no entry of their own. `context` is background, not an observation.\n"
    "First `together`: groups of two or more observations, at least one of them new, that TOGETHER show something about a hypothesis that none "
    "of them shows by itself. For every hypothesis, go through the earlier observations and ask whether one of them and a new one combine:\n"
    "- each supplies one step of a chain of reasoning, and only the whole chain decides, for or against (the book was returned by hand on "
    "Monday; the reader was abroad all week: together they rule out that the reader returned it);\n"
    "- together they show less than apart, because they report the same fact twice.\n"
    "Name only the observations the step needs, state the step in the reasoning, and give the value of the whole group. Observations that "
    "merely point the same way, or show the same mood or aim, are not a group: they are added up elsewhere. Often there is none; then return an empty list.\n"
    "Then `alone`: one entry for EVERY pair of a new observation and a hypothesis, zero included: how much that observation, by itself, speaks "
    "for the hypothesis (+) or against it (-). First the reasoning, then the value.\n"
    "- " + SCALE + "\n"
    "- An observation speaks for a hypothesis when it makes it more likely, either as a result of it (if the library's roof leaks, wet "
    "books are to be expected) or as a condition for it (the roof repair was called off). A condition may be quite ordinary in itself.\n"
    "- Ask what in the observation ties it to THIS hypothesis: its person, its object, or a step or trace of its act. Sharing the theme, the "
    "place or the mood is no tie. If the hypothesis names a person, what somebody unknown did speaks for it only if the observation points to "
    "that person. Nor is it enough that both would serve the same aim ('Anna is writing a novel': that somebody bought paper in her town is "
    "0).\n"
    "- It speaks against a hypothesis when it contradicts it, removes something it needs, or shows that something else was the cause.\n"
    "- These are 0, not negative: it only fails to confirm the hypothesis; it rules out some other explanation; it concerns something the "
    "hypothesis does not depend on.\n"
    "- Judge each pair by itself. That another hypothesis in the list, or something ordinary, would explain the observation as well is no "
    "reason for a lower value. Several may get high values, or none.\n"
    "- Rate what the observation shows, not how alarming, detailed or plausible the hypothesis sounds.\n"
    "- Read it as if no other observation existed. If the reasoning needs another one, that step belongs in `together`, and the value here is "
    "what is left without it, often 0 (that the reader was abroad says by itself nothing about who returned the book).\n"
    "Use the ids as given. Schema: {\"together\":[{\"hypothesis\":str,\"observations\":[str],\"reasoning\":str,\"value\":-1..1}],"
    "\"alone\":[{\"hypothesis\":str,\"observation\":str,\"reasoning\":str,\"value\":-1..1}]}", SupportOut, "reasoning")


def _fake(d: dict) -> dict:
    """Offline stand-in: shared words, and a few words that deny. Shows the flow, measures nothing."""
    deny = ("no fault", "not ", "never", "ruled out", "normal", "closed", "none")
    out = []
    for h in d["hypotheses"]:
        for o in d["new_observations"]:
            v = fit_of(o["text"], h["text"])
            v = 0.0 if v < 0.2 else v
            out.append({"hypothesis": h["id"], "observation": o["id"], "reasoning": "words in common" if v else "nothing in common",
                        "value": -v if any(w in o["text"].lower() for w in deny) else v})
    return {"alone": out, "together": []}


register_fake(SUPPORT.id, _fake)


@dataclass(frozen=True)
class Signal:
    observations: tuple[str, ...]
    hypothesis: str
    value: float
    reasoning: str
    version: int                      # the wording of the hypothesis that was assessed


@dataclass(frozen=True)
class Assessed:
    signals: tuple[Signal, ...]
    missing: tuple[tuple[str, str], ...]        # (observation, hypothesis) pairs the model left out twice: they stay unchecked
    source: str                                 # prompt version and model, kept with every signal


def assess_support(gw, st: State, new: tuple[str, ...], hypotheses: tuple[str, ...] | None = None, *, reverse: bool = False,
                   recorder=None) -> Assessed:
    """Assess the new observations against the hypotheses (default: all that are not rejected). Records nothing. `gw`: the gateway of a `Core`
    (`core.gw`). An answer that is too long is cut off and lost: then the hypotheses are split in two and asked about apart."""
    hs = tuple(h.id for h in st.hypotheses.values() if h.status != "rejected" and (hypotheses is None or h.id in hypotheses))
    try:
        return _assess(gw, st, new, hs, reverse=reverse, recorder=recorder)
    except LLMOutputError:
        if len(hs) < 2:
            raise
        k = len(hs) // 2
        a, b = (assess_support(gw, st, new, part, reverse=reverse, recorder=recorder) for part in (hs[:k], hs[k:]))
        return Assessed(a.signals + b.signals, a.missing + b.missing, a.source)


def _assess(gw, st: State, new: tuple[str, ...], hypotheses: tuple[str, ...] | None = None, *, reverse: bool = False,
                   recorder=None) -> Assessed:
    """One question. Pairs the model leaves out are asked for once more."""
    alone: dict[tuple[str, str], Signal] = {}
    groups: dict[tuple[tuple[str, ...], str], Signal] = {}
    want = tuple(h.id for h in st.hypotheses.values() if h.status != "rejected" and (hypotheses is None or h.id in hypotheses))
    todo, unknown = want, set(new) - set(st.observations)
    if unknown:
        raise KeyError(f"no such observation: {', '.join(sorted(unknown))}")
    pairs = lambda hs: [(o, h) for h in hs for o in new]
    for _ in range(2):
        if not todo or not new:
            break
        v = view(st, "assess_support", new=tuple(new), hypotheses=todo, reverse=reverse, earlier=gw.settings.max_earlier)
        out = gw.call(SUPPORT.id, v.given, prompt=SUPPORT, recorder=recorder)
        real = v.id
        for p in out.alone:
            o, h = real(p.observation), real(p.hypothesis)
            if o in new and h in todo and (o, h) not in alone:
                alone[o, h] = Signal((o,), h, round(p.value, 3), v.told(p.reasoning), st.hypotheses[h].version)
        for g in out.together:
            h, obs = real(g.hypothesis), tuple(sorted({real(o) for o in g.observations if real(o) in st.observations}))
            named = {o.strip() for o in g.observations}
            # an id that does not exist means the group is not what the model says it is: leave it out rather than guess
            if h in todo and len(obs) == len(named) >= 2 and set(obs) & set(new) and (obs, h) not in groups:
                groups[obs, h] = Signal(obs, h, round(g.value, 3), v.told(g.reasoning), st.hypotheses[h].version)
        todo = tuple(h for h in want if any((o, h) not in alone for o in new))
    return Assessed(signals=(*alone.values(), *groups.values()), missing=tuple(p for p in pairs(want) if p not in alone),
                    source=f"{SUPPORT.id} v{SUPPORT.version}, {gw.model_for(SUPPORT.tier)}")


def record(j: Journal, a: Assessed) -> tuple[Signal, ...]:
    """Write the signals to the journal. Left out: what a person has reviewed meanwhile, and signals for a hypothesis that was reworded,
    replaced or rejected while the model was answering. Returns what was written."""
    done = []
    for s in a.signals:
        st = j.state
        h = st.hypotheses.get(s.hypothesis)
        if h is None or h.version != s.version or h.status == "rejected":
            continue
        old = st.supports.get((s.hypothesis, s.observations))
        if old is not None and old.version == h.version and old.status != "proposed":
            continue
        j.add("support_set", by=MISTABRA, why=a.source, support={"observations": s.observations, "hypothesis": s.hypothesis, "value": s.value,
                                                                "reasoning": s.reasoning})
        done.append(s)
    return tuple(done)
