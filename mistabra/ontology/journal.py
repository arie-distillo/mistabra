"""The journal: an append-only list of events. The current state is what you get by applying them in order, and any earlier state is
what you get by stopping sooner. That is the audit trail and the playback.

    j = Journal()                          # or Journal("case.sqlite")
    j.add("risk_set", by="maya", risk={"id": "spoil", "text": "Vaccine stock spoils."})
    j.state                                # now
    j.at(5)                                # as it was after event 5
    j.timeline()                           # who did what, when and why

The rules that nobody can switch off live here, in `apply`: they hold however an event was produced.
- Only a person reviews. Mistabra never changes something a person has reviewed.
- A hypothesis is reworded by a person only. What Mistabra would reword, it proposes as a replacement.
- Mistabra may withdraw its own proposal, never a person's hypothesis.
- A replacement is carried out only when the new hypothesis was assessed against every relevant observation. It takes the place of an
  old one only if all the observations that support the old one support it too, and of an analyst's only with their approval.
- What a person rejected does not come back inside something longer: such a hypothesis waits until a person lets it in.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .combine import Thresholds
from .state import State
from .types import Conflict, Context, Frozen, Hypothesis, LeadsTo, Observation, Replacement, Risk, Support

MISTABRA = "mistabra"


class Event(Frozen):
    seq: int
    at: str
    by: str                                # "mistabra", or a person's name
    kind: str
    data: dict[str, Any]
    why: str = ""


class NotAllowed(ValueError):
    """The event breaks a rule that nobody can switch off. Nothing was recorded."""


def _need(ok: bool, why: str):
    if not ok:
        raise NotAllowed(why)


def _held(st: State, h: str) -> Hypothesis:
    _need(h in st.hypotheses, f"no hypothesis {h!r} now (it may have been replaced: see the timeline)")
    return st.hypotheses[h]


def _put(d: dict, k, v) -> dict:
    return {**d, k: v}


def _forget(st: State, gone: set[str]) -> State:
    """Hypotheses that were replaced, with their relationships. They stay in the journal."""
    keep = lambda d: {k: v for k, v in d.items() if v.hypothesis not in gone}
    return st.with_(hypotheses={k: v for k, v in st.hypotheses.items() if k not in gone}, supports=keep(st.supports), leads=keep(st.leads),
                    conflicts=keep(st.conflicts), earlier_wording=tuple(s for s in st.earlier_wording if s.hypothesis not in gone),
                    replacements={k: r for k, r in st.replacements.items() if k not in gone and set(r.old) - gone})


RELATIONS = {"support": ("supports", Support), "leads_to": ("leads", LeadsTo), "conflict": ("conflicts", Conflict)}


def _relate(st: State, by: str, name: str, raw: dict) -> State:
    """A relationship is assessed, or assessed again. It always belongs to the present wording, and starts unreviewed."""
    attr, cls = RELATIONS[name]
    h = _held(st, raw["hypothesis"])
    raw = {**raw, "version": h.version, "author": by, "status": "proposed"}
    if name == "support":
        for o in raw["observations"]:
            _need(o in st.observations, f"no observation {o!r}")
        raw["is_lambda"] = by != MISTABRA and not (raw.get("reasoning") or "").strip()
    if name == "leads_to":
        _need(raw["risk"] in st.risks, f"no risk {raw['risk']!r}")
    _need(by != MISTABRA or bool((raw.get("reasoning") or "").strip()), "what Mistabra assesses always comes with its reasoning")
    new, held = cls.model_validate(raw), getattr(st, attr)
    old = held.get(new.key)
    _need(by != MISTABRA or old is None or old.status == "proposed" or old.version != h.version,
          f"a person has reviewed this {name}; Mistabra does not change it")
    if by == MISTABRA and old is not None and old.author != MISTABRA and old.version == h.version:
        # Mistabra works out the reasoning and the value of a link an analyst made. It stays the analyst's link, and keeps its Lambda mark
        new = new.model_copy(update={"author": old.author, **({"is_lambda": old.is_lambda} if name == "support" else {})})
    return st.with_(**{attr: _put(held, new.key, new)})


def apply(st: State, e: Event) -> State:
    """The state after one event. Pure: the same events always give the same state."""
    d, by = e.data, e.by
    match e.kind:
        case "context_set":
            return st.with_(context=Context.model_validate(d["context"]))
        case "thresholds_set":
            return st.with_(thresholds=Thresholds.model_validate(d["thresholds"]))
        case "risk_set":
            r = Risk.model_validate(d["risk"])
            return st.with_(risks=_put(st.risks, r.id, r))
        case "observation_added":
            o = Observation.model_validate(d["observation"])
            _need(o.id not in st.observations, f"observation {o.id!r} is already there; observations never change")
            return st.with_(observations=_put(st.observations, o.id, o))
        case "relevance_set":
            _need(d["observation"] in st.observations and d["risk"] in st.risks, "relevance needs a known observation and risk")
            k = (d["observation"], d["risk"])
            _need(by != MISTABRA or k not in st.judged, "a person has judged this relevance; Mistabra does not change it")
            return st.with_(relevance=_put(st.relevance, k, bool(d["relevant"])), judged=st.judged | {k} if by != MISTABRA else st.judged)
        case "hypothesis_added":
            h = Hypothesis.model_validate({**d["hypothesis"], "author": by, "version": 1, "status": "proposed", "let_in": by != MISTABRA})
            _need(all(o in st.hypotheses and st.hypotheses[o].status == "rejected" for o in h.revives), "only a rejected hypothesis can be revived")
            _need(h.id not in st.hypotheses, f"hypothesis {h.id!r} is already there")
            _need(h.id not in st.ids_used, f"{h.id!r} was the id of a hypothesis that is gone; the audit trail needs a new one")
            return st.with_(ids_used=st.ids_used | {h.id}, hypotheses=_put(st.hypotheses, h.id, h.model_copy(
                update={"is_lambda": by != MISTABRA and not (h.reason or "").strip()})))
        case "hypothesis_reworded":
            h = _held(st, d["hypothesis"])
            _need(by != MISTABRA, "Mistabra never rewords a hypothesis: it proposes a replacement")
            _need(bool(d["text"].strip()) and d["text"].strip() != h.text, "a new wording is needed")
            confirmed = tuple(s for s in st.signals(h.id) if s.status == "confirmed")
            return st.with_(hypotheses=_put(st.hypotheses, h.id, h.model_copy(update={"text": d["text"].strip(), "version": h.version + 1, "let_in": True})),
                            earlier_wording=st.earlier_wording + confirmed)
        case "hypothesis_let_in":
            h = _held(st, d["hypothesis"])
            _need(by != MISTABRA, "only a person lets in what contains a rejected hypothesis")
            _need(st.waits(h.id), f"{h.id!r} does not wait for anyone")
            return st.with_(hypotheses=_put(st.hypotheses, h.id, h.model_copy(update={"let_in": True})))
        case "reached_independently":
            h = _held(st, d["hypothesis"])
            return st.with_(hypotheses=_put(st.hypotheses, h.id, h.model_copy(update={"independent": True})))
        case "support_set" | "leads_to_set" | "conflict_set":
            name = e.kind.removesuffix("_set")
            return _relate(st, by, name, d[name])
        case "reviewed":
            _need(by != MISTABRA, "only a person reviews")
            _need(d["status"] in ("confirmed", "rejected", "proposed"), "a review confirms, rejects, or takes a review back")
            if d["what"] == "hypothesis":
                h = _held(st, d["key"][0])
                return st.with_(hypotheses=_put(st.hypotheses, h.id, h.model_copy(update={"status": d["status"]})))
            attr, _ = RELATIONS[d["what"]]
            held = getattr(st, attr)
            k = tuple(tuple(x) if isinstance(x, list) else x for x in d["key"])
            _need(k in held, f"no such {d['what']}: {k}")
            _need(held[k].version == _held(st, held[k].hypothesis).version, "it was given to an earlier wording: assess it again first")
            return st.with_(**{attr: _put(held, k, held[k].model_copy(update={"status": d["status"]}))})
        case "replacement_proposed":
            r = Replacement.model_validate(d["replacement"])
            _held(st, r.new)
            for o in r.old:
                _held(st, o)
            _need(r.new not in r.old, "a hypothesis cannot replace itself")
            return st.with_(replacements=_put(st.replacements, r.new, r))
        case "replacement_done":
            _need(d["new"] in st.replacements, f"no replacement by {d['new']!r} is proposed")
            r = st.replacements[d["new"]]
            left = st.unchecked(r.new)
            _need(not left, f"{r.new!r} was not yet assessed against {', '.join(left)}")
            gone = {o for o in r.old if o in st.hypotheses and st.covered(o, r.new)}
            _need(by != MISTABRA or not any(st.needs_approval(o) for o in gone), "replacing an analyst's hypothesis needs their approval")
            _need(by != MISTABRA or not st.waits(r.new), "it contains a rejected hypothesis: a person must let it in")
            new = st.hypotheses[r.new]
            if by != MISTABRA:
                new = new.model_copy(update={"let_in": True})
            if len(r.old) == 1 and gone and st.hypotheses[r.old[0]].is_lambda:      # sharpening an intuition: still the analyst's
                new = new.model_copy(update={"is_lambda": True})
            st = st.with_(replacements={k: v for k, v in st.replacements.items() if k != r.new}, hypotheses=_put(st.hypotheses, new.id, new))
            return _forget(st, gone)
        case "replacement_withdrawn":
            _need(d["new"] in st.replacements, f"no replacement by {d['new']!r} is proposed")
            h = _held(st, d["new"])
            st = st.with_(replacements={k: v for k, v in st.replacements.items() if k != h.id})
            if not d.get("drop"):          # it existed before it was proposed: it stays
                return st
            _need(h.author == MISTABRA and not st.needs_approval(h.id), "a hypothesis that a person raised or reviewed is not withdrawn")
            return _forget(st, {h.id})
        case "replacement_declined":
            _need(by != MISTABRA, "only a person declines a proposal")
            _need(d["new"] in st.replacements, f"no replacement by {d['new']!r} is proposed")
            h = _held(st, d["new"])
            return st.with_(replacements={k: v for k, v in st.replacements.items() if k != h.id},
                            hypotheses=_put(st.hypotheses, h.id, h.model_copy(update={"status": "rejected"})))
    raise NotAllowed(f"unknown kind of event {e.kind!r}")


class Journal:
    def __init__(self, path: str | Path | None = None):
        self._events: list[Event] = []
        self._state = State()
        self._lock = threading.Lock()
        self._db = None
        if path is not None:
            self._db = sqlite3.connect(path, check_same_thread=False)
            self._db.executescript(
                "CREATE TABLE IF NOT EXISTS journal (seq INTEGER PRIMARY KEY, at TEXT, by TEXT, kind TEXT, data TEXT, why TEXT);"
                "CREATE TRIGGER IF NOT EXISTS journal_no_update BEFORE UPDATE ON journal BEGIN SELECT RAISE(ABORT, 'the journal is append-only'); END;"
                "CREATE TRIGGER IF NOT EXISTS journal_no_delete BEFORE DELETE ON journal BEGIN SELECT RAISE(ABORT, 'the journal is append-only'); END;")
            for seq, at, by, kind, data, why in self._db.execute("SELECT seq, at, by, kind, data, why FROM journal ORDER BY seq").fetchall():
                e = Event(seq=seq, at=at, by=by, kind=kind, data=json.loads(data), why=why)
                if seq != len(self._events) + 1:
                    raise ValueError(f"the journal has a gap before event {seq}")
                self._state = apply(self._state, e)
                self._events.append(e)

    @property
    def state(self) -> State:
        return self._state

    @property
    def events(self) -> tuple[Event, ...]:
        return tuple(self._events)

    def add(self, kind: str, *, by: str = MISTABRA, why: str = "", at: str | None = None, **data) -> Event:
        """Record one event. If a rule forbids it, NotAllowed is raised and nothing is recorded."""
        data = json.loads(json.dumps(data, default=lambda x: x.model_dump(mode="json") if hasattr(x, "model_dump") else list(x)))
        with self._lock:
            e = Event(seq=len(self._events) + 1, at=at or datetime.now(timezone.utc).isoformat(timespec="seconds"), by=by, kind=kind, data=data, why=why)
            new = apply(self._state, e)
            if self._db is not None:
                with self._db:
                    self._db.execute("INSERT INTO journal VALUES (?, ?, ?, ?, ?, ?)", (e.seq, e.at, e.by, e.kind, json.dumps(e.data, ensure_ascii=False), e.why))
            self._events.append(e)
            self._state = new
        return e

    def at(self, seq: int) -> State:
        """The state right after event `seq` (0: before the first)."""
        st = State()
        for e in self._events[:max(0, seq)]:
            st = apply(st, e)
        return st

    def timeline(self) -> list[dict]:
        """One line per event, in words that name the hypothesis as it was worded at that time."""
        out, st = [], State()
        for e in self._events:
            after = apply(st, e)
            out.append({"seq": e.seq, "at": e.at, "by": e.by, "what": _describe(e, st, after), "why": e.why})
            st = after
        return out

    def close(self):
        if self._db is not None:
            self._db.close()
            self._db = None


def _describe(e: Event, before: State, after: State) -> str:
    d = e.data
    name = lambda h: f"“{(before.hypotheses.get(h) or after.hypotheses.get(h)).text}”"
    match e.kind:
        case "context_set": return "set the context"
        case "thresholds_set": return "set the thresholds"
        case "risk_set": return f"{'changed' if d['risk']['id'] in before.risks else 'added'} the {after.risks[d['risk']['id']].kind} “{d['risk']['text']}”"
        case "observation_added": return f"added the observation “{d['observation']['text']}”"
        case "relevance_set": return f"judged {d['observation']} {'relevant' if d['relevant'] else 'not relevant'} to {d['risk']}"
        case "hypothesis_added":
            held = d["hypothesis"].get("revives") if e.by == MISTABRA else ()
            return f"raised the hypothesis {name(d['hypothesis']['id'])}" + (f"; it waits, because it contains the rejected {', '.join(map(name, held))}" if held else "")
        case "hypothesis_let_in": return f"let in the hypothesis {name(d['hypothesis'])}"
        case "hypothesis_reworded": return f"reworded {name(d['hypothesis'])} to “{d['text']}”"
        case "reached_independently": return f"reached {name(d['hypothesis'])} again, without seeing it"
        case "support_set":
            s = d["support"]
            v = s["value"]
            return f"assessed {' + '.join(s['observations'])} for {name(s['hypothesis'])}: {f'{v:+.2f}' if v else '0, no effect'}"
        case "leads_to_set": return f"assessed the effect of {name(d['leads_to']['hypothesis'])} on {d['leads_to']['risk']}: {d['leads_to']['value']:+.2f}"
        case "conflict_set": return f"warned that {name(d['conflict']['hypothesis'])} conflicts with the context: {d['conflict']['context']}"
        case "reviewed":
            h = d["key"][0]
            what = name(h) if d["what"] == "hypothesis" else f"the {d['what'].replace('_', ' ')} of {name(h)}"
            return f"{'took back the review of' if d['status'] == 'proposed' else d['status']} {what}"
        case "replacement_proposed":
            r = d["replacement"]
            return f"proposed {name(r['new'])} in place of {', '.join(name(o) for o in r['old'])}"
        case "replacement_done":
            old = before.replacements[d["new"]].old
            gone, kept = [o for o in old if o not in after.hypotheses], [o for o in old if o in after.hypotheses]
            return (f"{'replaced ' + ', '.join(map(name, gone)) + ' with ' if gone else 'accepted '}{name(d['new'])}"
                    + (f"; kept {', '.join(map(name, kept))}, which it does not cover" if kept else ""))
        case "replacement_withdrawn": return f"withdrew the proposal of {name(d['new'])}"
        case "replacement_declined": return f"declined {name(d['new'])}"
    return e.kind
