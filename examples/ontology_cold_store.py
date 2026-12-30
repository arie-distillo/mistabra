"""The new ontology on a small case: a pharmacy's vaccine store was too warm, and nobody knows why.

    python examples/ontology_cold_store.py            # with the model configured in .env (see .env.example)
    python examples/ontology_cold_store.py --offline  # the offline stand-in: shows the flow, not the reasoning

What to look at: the analyst's hypothesis is assessed like Mistabra's own; everyday explanations (baselines) stand beside it and never lower
its strength; every step is in the journal, so an earlier state can be played back.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mistabra.core import Core, Settings  # noqa: E402
from mistabra.ontology import Journal, Observation, observe, study  # noqa: E402

SITE = ("The pharmacy keeps vaccines in a cold store between 2 and 8 °C. Two compressors cool it. A logger records the temperature, "
        "and an alarm sounds when the door stays open for more than a minute.")
REPORTS = [
    ("o1", "cleaner", "The door of the cold store was ajar when I arrived on Saturday morning."),
    ("o2", "alarm log", "The alarm on the door of the cold store was silenced at 01:40 on Monday, during a night delivery."),
    ("o3", "logger", "Readings of the cold store are missing from 01:45 to 02:25 on Monday; the first one after the gap is too warm, 8.4 °C."),
    ("o4", "canteen", "The canteen has a new coffee machine."),
]


def main(offline: bool = False, path: str | None = None) -> Journal:
    core = Core(Settings.from_env(**({"force_fake": True} if offline else {})))
    j = Journal(path)                      # in memory, or a file such as "case.sqlite"
    j.add("thresholds_set", by="maya", thresholds=core.settings.thresholds())
    j.add("context_set", by="maya", context={"version": "1", "documents": [{"id": "site", "text": SITE}]})
    j.add("risk_set", by="maya", risk={"id": "spoil", "text": "Vaccines in the cold store get too warm and spoil."})

    # an intuition: no reason given, so it is marked Lambda; it is linked and assessed like any other hypothesis
    j.add("hypothesis_added", by="maya", hypothesis={"id": "H1", "text": "The door of the cold store is left open during night deliveries, and the vaccines get too warm."})
    study(j, core.gw, ("H1",))

    for oid, source, text in REPORTS:
        new = observe(j, core.gw, Observation(id=oid, text=text, source=source, credibility=0.8))
        print(f"{oid}: {text}\n    new hypotheses: {', '.join(new) or 'none'}")

    st = j.state
    print("\nHypotheses and their strength:")
    for h in sorted(st.hypotheses, key=lambda h: -st.strength(h)):
        kind = st.kind(h, "spoil")
        label = f", {st.compare(h, 'spoil').label}" if kind == "working" else ""
        print(f"  {st.strength(h):.2f}  {h:3} [{kind}{label}] {st.hypotheses[h].text}")

    for new, r in st.replacements.items():       # Mistabra never replaces an analyst's hypothesis by itself
        print(f"\n{new} is proposed in place of {', '.join(r.old)}; it waits for your approval:\n"
              f'  j.add("replacement_done", by="maya", new="{new}")   or   j.add("replacement_declined", by="maya", new="{new}")')

    print("\nThe last steps in the journal:")
    for e in j.timeline()[-3:]:
        print(f"  {e['seq']:3} {e['by']}: {e['what']}")
    half = len(j.events) // 2
    print(f"\nAfter step {half} there were {len(j.at(half).hypotheses)} hypotheses; now there are {len(st.hypotheses)}.")
    return j


if __name__ == "__main__":
    main(offline="--offline" in sys.argv)
