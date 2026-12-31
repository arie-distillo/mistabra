"""Refine or join hypotheses, and carry out the replacement when the rules allow it (docs/ontology.md).

A sharper or joined hypothesis is first a proposal. It is linked and assessed like any other, against every relevant observation, and only
then compared with what it would replace:
- it takes the place of an old one only if it says all that matters in the old one: who, what, with what aim, each step. So 'plan a burglary'
  never replaces 'plan an attack', and a chain may replace its steps;
- and only if all the observations that support the old one support it too. A part it does not cover stays;
- if it covers none, does not affect the risk, or is clearly weaker than what it covers, it is withdrawn;
- an analyst's hypothesis, or one the analyst confirmed, waits for their approval: `journal.add("replacement_done", by="maya", new=...)`, or
  "replacement_declined". So does a proposal that contains a hypothesis they rejected.
"""
from __future__ import annotations

from dataclasses import dataclass

from pydantic import Field

from ..core.llm.fake import register_fake
from ..core.llm.prompts import MATERIAL, Out, Prompt
from .generate import ABOUT_ITSELF, ONE_CAUSE, Draft, _plain, compare, repeats, revived
from .journal import MISTABRA, Journal
from .state import State
from .visibility import view

MOST = 2                                   # proposals for one observation
COVERS_NONE = "it does not account for everything that supports what it would replace"


class ProposalOut(Out):
    reasoning: str = Field(min_length=8, description="which observations tie the entries together, and by which route; or what makes one sharper")
    replaces: list[str] = Field(description="ids of the entries whose place it takes")
    text: str = Field(min_length=8, description="one cause or mechanism, one sentence")


class StepOut(Out):
    first: str = Field(description="id of the entry that comes first")
    then: str = Field(description="id of another entry, which follows from it")
    how: str = Field(min_length=3, description="the route from one to the other, a few words")


class ProposalsOut(Out):
    steps: list[StepOut]                 # looked for first: a chain is easily missed when there are many entries
    proposals: list[ProposalOut]


DEVELOP = Prompt("hypotheses.develop", "5",
    "You are a careful analyst. You read reports together that others filed apart, and you say plainly what is conjecture. " + MATERIAL
    + " Output only valid JSON.",
    "`hypotheses` are the causes considered so far for the outcome in `risk`. `supported_by` lists the observations that speak for each. Read "
    "`observations` as a whole.\n"
    "steps, before anything else: go through the entries pair by pair, above all those about different things or equipment. Could one, if "
    "true, bring about, worsen, hide or explain the other, by a route that the observations fit in time and place? Then give both ids, `first` "
    "and `then`, and how. That an entry leads to the outcome in `risk` is known and is no step. If there are none, return an empty list.\n"
    "Then `proposals`: do the observations allow a better statement than the entries make apart? `context` is background. Three ways, "
    "the first being worth most:\n"
    "- join: two or more entries are steps of ONE chain (see your `steps`), or traces of one cause. For example 'a fallen tree dams the brook', 'the mill's cellar "
    "fills with water' and 'the fuse box fails': 'a fallen tree dams the brook, which fills the mill's cellar and shorts the fuse box'. There must "
    "be a route by which one leads to the next, and the observations must fit it in time and place. That things happened in the same night is not "
    "enough;\n"
    "- merge: two or more entries say nearly the same, or one contains the other. Write the one that says it best;\n"
    "- refine: the observations show the mechanism of one entry more precisely than it is worded (who, what, by which route), or show that it works "
    "differently.\n"
    "Not a better statement: a list or a summary ('equipment and procedures failed'), a more general wording, or the same cause with a "
    "figure, an hour or a name added.\n"
    "Each proposal, in this order:\n"
    "reasoning: what ties the entries together, or what makes the new wording sharper.\n"
    "replaces: the ids of the entries whose place it takes: only those of which the new text says all that matters, and whose every supporting "
    "observation it accounts for as well. Leave out an entry that has something of its own, such as another aim or another person.\n"
    "text: the new wording. It:\n" + ONE_CAUSE +
    "- affects the outcome in `risk`.\n"
    f"At most {MOST}, best first. Usually there is nothing to improve; then return an empty list.\n"
    "Schema: {\"steps\":[{\"first\":str,\"then\":str,\"how\":str}],\"proposals\":[{\"reasoning\":str,\"replaces\":[str],\"text\":str}]}", ProposalsOut, "reasoning")

register_fake(DEVELOP.id, lambda d: {"steps": [], "proposals": []})


@dataclass(frozen=True)
class Proposal:
    text: str
    old: tuple[str, ...]
    why: str


def candidates(st: State, risk: str) -> tuple[str, ...]:
    """Working hypotheses that something speaks for, and that no open proposal concerns."""
    busy = {x for r in st.replacements.values() for x in (r.new, *r.old)}
    return tuple(h for h in st.of_kind(risk, "working") if h not in busy and st.side(h).accounts_for)


def worth_developing(st: State, risk: str, observation: str) -> bool:
    """The new observation speaks for a working hypothesis, and it is not the only thing there is: there is something to read together."""
    hs = candidates(st, risk)
    mine = [h for h in hs if observation in st.side(h).accounts_for]
    return bool(mine) and (len(hs) > 1 or any(len(st.side(h).accounts_for) > 1 for h in mine))


def propose(gw, st: State, risk: str, *, recorder=None) -> tuple[Proposal, ...]:
    hs = candidates(st, risk)
    if not hs:
        return ()
    v = view(st, "refine_or_join", risk=risk, hypotheses=hs, earlier=gw.settings.max_earlier)
    out = gw.call(DEVELOP.id, v.given, prompt=DEVELOP, recorder=recorder)
    found = []
    for p in out.proposals[:MOST]:
        old = tuple(dict.fromkeys(h for h in map(v.id, p.replaces) if h in hs))
        if old and not any(set(old) & set(f.old) for f in found):      # an entry gives way to one proposal at most
            found.append(Proposal(v.told(p.text), old, v.told(p.reasoning)))
    return tuple(found)


def settle(j: Journal, new: str, risk: str, *, fresh: bool) -> str:
    """Decide on a proposal once it was assessed. Returns replaced | waiting | withdrawn. `fresh`: it was written for this proposal."""
    st = j.state
    covered = [o for o in st.replacements[new].old if o in st.hypotheses and st.covered(o, new)]
    gap = max((st.strength(o) for o in covered), default=0.0) - st.strength(new)
    reason = ("it was not assessed against every observation" if st.unchecked(new) else
              "it does not affect the risk" if st.kind(new, risk) != "working" else
              COVERS_NONE if not covered else
              "it is clearly less supported than what it would replace" if gap >= st.thresholds.stands_out_margin - 1e-9 else "")
    if reason:
        j.add("replacement_withdrawn", by=MISTABRA, new=new, drop=fresh and not st.needs_approval(new), why=reason)
        return "withdrawn"
    if st.waits(new) or any(st.needs_approval(o) for o in covered):
        return "waiting"
    j.add("replacement_done", by=MISTABRA, new=new, why="every observation that supports what it replaces supports it too")
    return "replaced"


def develop(j: Journal, gw, risk: str, *, recorder=None) -> dict[str, str]:
    """Propose, assess and settle. Returns what became of each proposal, by hypothesis id."""
    from .observe import assess_new, new_id, study
    out: dict[str, str] = {}
    for p in propose(gw, j.state, risk, recorder=recorder):
        st, d = j.state, Draft(p.text, p.why, False)
        old = tuple(o for o in p.old if o in st.hypotheses)
        if not old or ABOUT_ITSELF.search(p.text):
            continue
        said = compare(gw, st, [d], old, recorder=recorder)
        twin = next((h.id for h in st.hypotheses.values() if _plain(h.text) == _plain(p.text)), None) or next(
            (h for (_, h), v in said.items() if v == (True, True) and repeats(st, d, h)), None)
        old = tuple(o for o in old if said.get((0, o), (False, False))[0])         # only what the new one says as well
        if not old:
            continue
        agreed = {x for o in old for x in j.state.hypotheses[o].revives}           # a person let an old one in with it: they need not say so twice
        back = tuple(x for x in revived(st, said, 0, p.text) if x not in agreed)
        if twin is None:
            h, fresh = new_id(j.state), True
            j.add("hypothesis_added", by=MISTABRA, why=p.why, hypothesis={"id": h, "text": p.text, "revives": back})
        else:                              # an entry that exists already says it: it may take the place of the others
            h, fresh = twin, False
            old = tuple(o for o in old if o != h)
            if not old or h not in candidates(j.state, risk):
                continue
        j.add("replacement_proposed", by=MISTABRA, why=p.why, replacement={"new": h, "old": old, "reasoning": p.why})
        if fresh:                          # first what decides most proposals: does it cover anything? Only then is the rest worth asking
            assess_new(j, gw, (h,), recorder=recorder)
            if not any(j.state.covered(o, h) for o in old if o in j.state.hypotheses):
                j.add("replacement_withdrawn", by=MISTABRA, new=h, drop=True, why=COVERS_NONE)
                out[h] = "withdrawn"
                continue
            study(j, gw, (h,), recorder=recorder)
        out[h] = settle(j, h, risk, fresh=fresh)
    return out
