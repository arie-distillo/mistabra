"""What happens when an observation arrives: the actions in their order, each writing to the journal.

    from mistabra.core import Core
    observe(journal, Core(settings).gw, Observation(id="O7", text="...", source="Staff notes"))

1. select        is it relevant to a risk? If to none, it is kept and nothing else happens
2. assess        it, against every hypothesis there is, working and baseline alike, in one unlabelled list
3. generate      an everyday explanation if no baseline accounts for it, and working hypotheses. Neither step sees the other's
4. link, check   the new hypotheses to the risks, which decides what they are, and against the context
5. assess        the new hypotheses, against every relevant observation

Refining and joining are not done yet (step 4 of the change plan).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from .assess import assess_support, record
from .generate import MOST, generate_baselines, generate_working, needs_baseline, without_repeats
from .journal import MISTABRA, Journal
from .link import check_context, link_to_risk, record_conflicts, record_links
from .state import State
from .types import Observation
from .visibility import view

PAIRS = 24                                 # at most this many values in one answer: a longer one is cut off


def select(gw, st: State, observation: str, risk: str, *, recorder=None) -> tuple[bool, str]:
    """Is the observation relevant to the risk? The fast model decides, with radars written from the risk and the context alone."""
    docs = [f"[{d.title or d.id}] {d.text}" for d in st.context.documents]
    radars = gw.call("radar.derive", {"risk_text": st.risks[risk].text, "context": docs}, recorder=recorder).radars      # asked once, then cached
    v = view(st, "select", risk=risk, new=(observation,))
    o = v.given["observations"][0]
    out = gw.call("episode.triage", {"risk_text": st.risks[risk].text, "episode": {"text": o["text"], "source": o["source"]},
                  "radars": [{"index": i, "query": r.query.strip()} for i, r in enumerate(radars)],
                  "held_hypotheses": [{"id": h["id"], "claim": h["text"], "status": "proposed"} for h in v.given["hypotheses"]]}, recorder=recorder)
    if out.asks_assessor:                  # a text that asks to be ignored is never dropped on the fast model's word
        return True, "the text asks whoever assesses it for something, so it is looked at"
    return out.relevant and out.confidence >= gw.settings.relevance_threshold, v.told(out.why)


def _name(st: State) -> str:
    n = len(st.hypotheses) + 1
    while f"M{n}" in st.hypotheses:
        n += 1
    return f"M{n}"


def assess_new(j: Journal, gw, hypotheses: tuple[str, ...], *, recorder=None) -> None:
    """New or reworded hypotheses against every relevant observation they were not yet assessed against."""
    st = j.state
    left = tuple(dict.fromkeys(o for h in hypotheses for o in st.unchecked(h)))
    size = max(1, PAIRS // max(1, len(hypotheses)))
    parts = [left[i:i + size] for i in range(0, len(left), size)]      # each part sees all the others as earlier observations
    with ThreadPoolExecutor(max(1, gw.settings.concurrency)) as ex:
        for a in list(ex.map(lambda p: assess_support(gw, st, p, hypotheses, recorder=recorder), parts)):
            record(j, a)


def add_drafts(j: Journal, gw, drafts, *, recorder=None) -> tuple[str, ...]:
    """Add what is new, note what was reached again, then link, check and assess the new ones. Returns their ids."""
    kept, again = without_repeats(gw, j.state, tuple(drafts), recorder=recorder)
    for a in again:
        h = j.state.hypotheses.get(a.hypothesis)
        if a.draft.independent and h is not None and not h.independent and h.status != "rejected":
            j.add("reached_independently", by=MISTABRA, hypothesis=h.id, why=a.draft.why)
    ids = []
    for d in kept:
        ids.append(_name(j.state))
        j.add("hypothesis_added", by=MISTABRA, why=d.why, hypothesis={"id": ids[-1], "text": d.text, "independent": d.independent})
    study(j, gw, tuple(ids), recorder=recorder)
    return tuple(ids)


def study(j: Journal, gw, hypotheses: tuple[str, ...], *, recorder=None) -> None:
    """Everything a new or reworded hypothesis goes through, whoever wrote it."""
    if not hypotheses:
        return
    st, model = j.state, gw.model_for("reasoning")
    with ThreadPoolExecutor(2) as ex:
        links, found = ex.submit(link_to_risk, gw, st, hypotheses, recorder=recorder), ex.submit(check_context, gw, st, hypotheses, recorder=recorder)
        record_links(j, links.result(), why=f"risk.link, {model}")
        record_conflicts(j, found.result(), why=f"context.check, {model}")
    assess_new(j, gw, hypotheses, recorder=recorder)


def observe(j: Journal, gw, observation: Observation, *, recorder=None) -> tuple[str, ...]:
    """Take in one observation. Returns the ids of the hypotheses it led to."""
    if not any(r.active for r in j.state.risks.values()):
        raise ValueError("there is no active risk or objective to watch for")
    o = observation.id
    j.add("observation_added", by=MISTABRA, observation=observation)
    risks = [r.id for r in j.state.risks.values() if r.active]
    with ThreadPoolExecutor(max(1, gw.settings.concurrency)) as ex:
        st = j.state
        for r, (yes, why) in zip(risks, list(ex.map(lambda r: select(gw, st, o, r, recorder=recorder), risks))):
            j.add("relevance_set", by=MISTABRA, observation=o, risk=r, relevant=yes, why=why)
    relevant = [r for r in risks if j.state.is_relevant(o, r)]
    if not relevant:
        return ()
    if any(h.status != "rejected" for h in j.state.hypotheses.values()):
        record(j, assess_support(gw, j.state, (o,), recorder=recorder))
    st = j.state
    with ThreadPoolExecutor(max(1, gw.settings.concurrency)) as ex:
        jobs = [ex.submit(generate_working, gw, st, r, (o,), recorder=recorder) for r in relevant]
        jobs += [ex.submit(generate_baselines, gw, st, r, (o,), recorder=recorder) for r in relevant if needs_baseline(st, r, o)]
        drafts = [d for x in jobs for d in x.result()]
    return add_drafts(j, gw, drafts, recorder=recorder)
