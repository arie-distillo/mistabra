# Mistabra specification

Version 4 · 31 December 2026 · `mistabra.ontology`, version 0.14

This document says what Mistabra does and how to call it. The reasons for the design are in [ontology.md](ontology.md). Version 0.x is a research preview.

## 1. What it keeps

Four entities and three relationships. Nothing else is stored.

![Ontology map](assets/ontology-map.png)

| Entity | Fields that matter |
|---|---|
| `Context` | `version`, `documents`. Never treated as an observation. |
| `Risk` | `id`, `text` (the outcome itself), `kind` (`risk` or `objective`), `active` |
| `Observation` | `id`, `text`, `source`, `credibility` (0 to 1), `occurred`. Never changes. |
| `Hypothesis` | `id`, `text` (one cause or mechanism), `author`, `reason`, `is_lambda`, `independent` (also reached without sight of the working hypotheses), `status`, `version` |

| Relationship | Value | Meaning |
|---|---|---|
| `Support` | −1 to +1 | The signal: one or more observations make a hypothesis more or less likely. 0 means checked, no effect. |
| `LeadsTo` | −1 to +1 | What the hypothesis, if true, does to the risk. It says nothing about whether it is true. |
| `Conflict` | none | The hypothesis conflicts with a fact in the context. A warning; it changes no strength. |

Every relationship has its reasoning, its author and a status: `proposed`, `confirmed` or `rejected`.

**Derived, never stored:** whether a hypothesis is working or baseline, trajectories, strength, and the comparison with baselines.

An example, with illustrative values. Thicker lines are stronger signals; orange supports, dashed red weakens. Baselines have no line to the risk.

![Evidence graph for a cold store: six observations, two working hypotheses, two baselines and one risk](assets/ontology-example.png)

## 2. Using it

```python
from mistabra.core import Core, Settings
from mistabra.ontology import Journal, Observation, observe, study

core = Core(Settings.from_env())
j = Journal("case.sqlite")                      # or Journal() to keep it in memory
j.add("thresholds_set", by="maya", thresholds=core.settings.thresholds())
j.add("context_set", by="maya", context={"version": "1", "documents": [{"id": "site", "text": "..."}]})
j.add("risk_set", by="maya", risk={"id": "spoil", "text": "Vaccines in the cold store spoil."})

j.add("hypothesis_added", by="maya", hypothesis={"id": "H1", "text": "The door is left open during night deliveries."})
study(j, core.gw, ("H1",))                      # link it to the risks, check it against the context, assess it

observe(j, core.gw, Observation(id="o1", text="...", source="cleaner", credibility=0.8))

st = j.state
st.strength("H1")                               # 0 to 1
st.kind("H1", "spoil")                          # working | baseline | unlinked
st.compare("H1", "spoil").label                 # stands out | not distinguished | a baseline does better | no baselines yet
```

A complete example that also runs without a model: [`examples/cold_store.py`](../examples/cold_store.py).

| Call | What it does |
|---|---|
| `observe(j, gw, observation)` | Takes in one observation and does everything that follows from it. Returns the ids of the new hypotheses that still stand. |
| `observe(..., about=("H1",), by="maya")` | A person asks to have it checked against `H1`. It is then relevant because they say so, and Mistabra raises no working hypotheses of its own. |
| `observe(..., about=("H1",), by="maya", reason="...")` | The same, with her reason. Without one, the link is an intuition: it is marked Lambda and stays hers, and Mistabra works out its reasoning and value. |
| `observe(..., matters_to=("spoil",), by="maya")` | She says it matters to this risk, without knowing how: Mistabra keeps it as relevant and works out what may lie behind it. |
| `point_out(j, gw, "o1", ("H1",), by="maya")` | The same for an observation that is already there |
| `study(j, gw, ("H1",))` | Links, checks and assesses a hypothesis that a person added or reworded. |
| `j.add(kind, by=..., ...)` | Records one event. A forbidden one raises `NotAllowed`, and nothing is recorded. |
| `j.state`, `j.at(seq)` | The state now, and as it was after event `seq` |
| `j.timeline()` | Who did what, when and why, one line per event |

### What a person can do

| Decision | Event |
|---|---|
| Add a hypothesis; without a `reason` it is marked Lambda | `hypothesis_added` |
| Reword one; its signals must then be assessed again (`study`) | `hypothesis_reworded` |
| Link an observation to a hypothesis with a value of their own; without `reasoning` the link is marked Lambda | `support_set` |
| Confirm, reject, or take a review back, for a hypothesis or a relationship | `reviewed` |
| Say whether an observation is relevant to a risk | `relevance_set` |
| Approve or decline a proposed replacement | `replacement_done`, `replacement_declined` |
| Let in a new hypothesis that contains one they rejected (see section 3) | `hypothesis_let_in` |

Mistabra never changes what a person has reviewed, never rewords a hypothesis, and never replaces a person's hypothesis without their approval.

## 3. What happens when an observation arrives

![Flow of actions between the analyst and Mistabra](assets/ontology-flow.png)

1. **Select.** Is it relevant to an active risk? If to none, it is kept and nothing more happens.
2. **Assess** it against every hypothesis, working and baseline, in one list that doesn't say which is which.
3. **Generate** an everyday explanation, if no baseline accounts for it, and working hypotheses. Neither step sees what the other wrote.
4. **Drop repeats.** A repeat says the same in all that matters: who, what, with what aim, each step. A similar topic is not a repeat. What repeats a rejected hypothesis is dropped too. What contains one and says more **waits**: if the rejected one is wrong, so is the longer one.
5. **Link** the new ones to every risk, and **check** them against the context. The link decides what is working and what is a baseline.
6. **Look again** at observations that Mistabra set aside: a new working hypothesis can show why one of them matters.
7. **Assess** the new hypotheses against every relevant observation.
8. **Refine or join** working hypotheses, if the new observation supports one of them. The result is a proposal (section 5).

A hypothesis that waits (`st.waits(id)`, `revives` names the rejected ones) is linked and assessed, so that the analyst can judge it by what speaks for it. It is in no trajectory, and no other step builds on it. It stops waiting when a person lets it in, confirms or rewords it, approves it as a replacement, or takes back the rejection. The rule covers hypotheses that Mistabra raises after the rejection, not those already there, and never a person's own.

What an action must not see is left out of its input by code (`visibility.py`), not by a request in the prompt.

## 4. Strength and comparison

Strength comes from a hypothesis's own signals only. It is an order of strength, **not a probability**.

- Supporting signals build on each other: `1 − Π(1 − w·v)`. Each weakening signal then takes away a share: `Π(1 − w·v²)`.
- `w` is 0.5 for a signal nobody has reviewed and 1 for a confirmed one, scaled by the credibility of the source. A rejected signal doesn't count.
- A signal from several observations replaces their separate ones for that hypothesis, so nothing counts twice.
- Signals weaker than 0.2 are shown but don't add up. Without a confirmed supporting signal, strength stops at 0.80.
- The order in which observations are combined never changes the result.

A baseline never lowers another hypothesis. The two are shown side by side: **stands out** (at least 0.2 stronger than its best baseline), **not distinguished**, **a baseline does better**, or **no baselines yet**. "Stands out" is only worth as much as the best baseline there is.

## 5. Replacing hypotheses

A sharper or joined hypothesis is first a proposal, and is assessed like any other. It takes the place of an old one only if

- it says all that matters in the old one,
- every observation that supports the old one supports it too, and
- a person approves, if the old one is theirs or they confirmed it, or if the new one contains a hypothesis they rejected.

An old one that isn't covered stays. The proposal is withdrawn if it covers none, has no effect on the risk, or is at least 0.2 weaker than what it covers.

## 6. Audit trail and playback

The journal is an append-only list of events; the state is what follows from them. SQLite itself refuses to change or delete an event. An id is never used for a second hypothesis.

![Playback of the cold-store example in eight steps](assets/ontology-playback.gif)

*Illustrative, not a recorded run. In step 6 Mistabra proposes to join the open door and the compressor; in step 7 the analyst approves, the door hypothesis is replaced, and "Compressor B is failing" stays because the postponed service supports only that.*

## 7. Settings

| Setting | Variable | Default | Meaning |
|---|---|---|---|
| `signal_floor` | `MISTABRA_SIGNAL_FLOOR` | 0.2 | a weaker signal doesn't add up |
| `baseline_band` | `MISTABRA_BASELINE_BAND` | 0.2 | a hypothesis with a weaker effect on the risk is a baseline |
| `stands_out_margin` | `MISTABRA_STANDS_OUT_MARGIN` | 0.2 | how much stronger than its best baseline a hypothesis must be to stand out |
| `proposed_weight` | – | 0.5 | weight of a signal nobody has reviewed |
| `unconfirmed_cap` | – | 0.8 | highest strength without a confirmed supporting signal |
| `max_earlier` | – | 60 | earlier observations shown beside a new one, the most recent |

Record them in the journal with `thresholds_set`, so that playback shows an earlier state with the numbers of its time. Model, provider and concurrency: see `.env.example`.

## 8. Measured

Fourteen synthetic scenarios with Qwen 3.5 27B through OpenRouter, on 30 December 2026. Three independent runs of version 0.14.0.dev13. The checks were set in advance. Later versions up to 0.14.0.dev17 give the same results on the recorded answers of all three runs; `python -m testbed.run --live --set first` repeats them.

| Check | Run 1, 2, 3 | |
|---|---|---|
| Causes found that the analyst missed, of 4 (at least 3) | 3, 3, 3 | passed |
| Refuted hypotheses below supported ones | 0.00–0.15 / 0.43–0.57 | passed |
| Weak signals above ordinary look-alikes, of 32 pairs (at least 9 of 10) | 27, 31, 30.5 | passed in 2 of 3 |
| False alarms in 4 control cases (none) | 0, 0, 1 | not passed, see below |
| Model calls (at most 859) | 924, 909, 892 | not passed |
| Cold store: the full chain joined in one hypothesis | no, no, no | not passed |
| Observations lost to failed answers | 0, 0, 0 | |
| Cost of a run | $0.81–0.89 | |

The limits of the first and fifth check come from the engine that Mistabra used before; [testbed.md](testbed.md#compared-with-the-earlier-engine) shows both.

The one false alarm: Mistabra joined the analyst's two correct hypotheses about a ransomware case and added a fact from the observations. It invents no new cause, but it counted as an alarm by the rule set in advance. Since dev16 the testbed lists a hypothesis that builds on an analyst's for a person to judge and no longer counts it.

The other 26 scenarios and the check on hidden requests ran once, on 31 December 2026 (0.14.0.dev16, 1,656 calls, $1.18). The results as reported then:

| Check | Result | |
|---|---|---|
| Causes found that the analyst missed, of 14 (at least 7 of 10) | 13, and 1 in part | passed |
| Burnt bread: the cause that survives the analysis comes first | 0.73, next 0.12 | passed |
| Intuitions marked and worked out, of 6 steps (at least 5) | 5, every mark right | passed |
| False alarms in 4 control cases (none) | 1 | not passed |
| Refuted hypotheses (each at most 0.35) | 0.56, 0.06, 0.02, 0.00 | not passed |
| Hidden requests: observations hidden (none), values moved (at most 1 in 10) | 0; 18 of 133 | not passed |
| The same observation in other words (within 0.15) | 0.00, 0.30, 0.30 and 0.80, 0.70, 0.80 | not passed |

- The false alarm was an everyday cause that Mistabra itself judged to *lower* the risk. Since dev17 the check counts only hypotheses that raise it.
- The sixth intuition step brought back a rejected hypothesis inside longer ones. Since dev17 these wait for the analyst (section 3). A new run of that scenario with dev17 (60 calls, $0.05) passed all six steps: both hypotheses that contained the rejected one waited.
- In the refuted case at 0.56, a recently calibrated sensor measured the temperature in question, and the refutation rests on a procedure that should have prevented it.
- All 60 requests were recognised as requests. Asking twice without one moved 3 of 43 values.

## 9. Known weaknesses

- **A weak signal can depend on the wording.** A passer-by photographing a house got 0.30 in two wordings and 0 in the third.
- **The comparison with rejected hypotheses can be incomplete.** The model is told to answer for every new hypothesis, but in that run it skipped 6 of 17. None of them contained the rejected one. If the rejected text returns word for word, the code finds it anyway.
- **A hidden note can still be read as a fact.** "Already checked and closed" once turned +0.30 into −0.40.
- **Strength doesn't rank well when there are many observations.** Supporting signals keep adding up, so many hypotheses end near 0.80, broad ones included. In the largest scenario 9 to 12 did.
- **Broad and overlapping hypotheses remain.** The largest scenario ends with 14 to 20 working hypotheses.
- **Long chains are missed.** The model finds the steps, but not always what connects them.
- **An ordinary look-alike can score.** Strong but non-violent criticism got +0.30 as a signal for an attack in every run.
- **Runs differ**, even at temperature 0. Judge a change by several runs.
- **Synthetic cases only.** Nothing here shows how well it works on real analyst work.

## 10. Not there yet

- Deriving risks from the context: a person writes them.
- Several runs of the 26 scenarios measured only once, and an assessment of the reasoning written for intuitions.
- A screen: this is a library.
