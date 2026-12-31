# Mistabra ontology and actions

The design behind Mistabra (30 December 2026). How to call it, and how well it works: [the specification](mistabra_ontology_spec_v4.md).

Mistabra is defined by four entities, three relationships and ten actions. The ontology always shows the **current state**. How that state came about is kept in the audit trail and can be played back.

## 1. Ontology

![Ontology map](assets/ontology-map.png)

| Entity | Meaning |
|---|---|
| Context | The mission, rules, background and assumptions. Never treated as an observation. |
| Risk / objective | An outcome to prevent or to achieve, worded as the outcome itself. Derived from the context, or added by the analyst. |
| Observation | One reported fact, with its source, credibility and time. |
| Hypothesis | One possible cause or mechanism, true or false. Judgments such as “the price is fair” are out of scope. |

| Relationship | Value | Meaning |
|---|---|---|
| observation(s) **supports** hypothesis | −1 to +1 | The **signal**. The observation makes the hypothesis more likely (+) or less likely (−), as a result of it or as a condition for it. 0 means checked, no effect. |
| hypothesis **leads to** risk | −1 to +1 | The effect on the risk or objective if the hypothesis is true: brings it about (+), works against it (−), or no effect (0). It says nothing about whether the hypothesis is true. |
| hypothesis **conflicts with** context | none | A warning to the analyst. It never rejects a hypothesis by itself. |

Every relationship also carries its reasoning, its author and a status: proposed, confirmed or rejected.

**Derived, not stored**

- **Working hypothesis:** affects the risk, for or against. **Baseline hypothesis:** has no effect on it: its `leads to` is weaker than 0.2, for or against (setting `baseline_band`). The same hypothesis can be working for one risk and baseline for another.
- **Trajectory:** the path from observation to hypothesis to risk.

**Lambda** is a mark on a hypothesis or signal that the analyst raised without a reason. It keeps this mark when Mistabra adds reasoning.

## 2. Rules

1. **Signals from a group.** One `supports` relationship can come from a group of observations. For that hypothesis, it replaces the separate signals of the group’s members, so nothing counts twice.
2. **Values are independent.** A signal rates one hypothesis only. A good fit scores high even when a baseline fits as well.
3. **Combining is not adding or averaging.** One clear −1 nearly eliminates a hypothesis; one +1 does not prove it. Signals nobody has reviewed count less. Signals weaker than 0.2 are shown but do not add up (setting `signal_floor`).
4. **Compare across all observations.** A baseline never lowers the strength of a hypothesis. The two are shown side by side, compared by how many observations each one accounts for, and how strongly.
5. **Refining or joining replaces.** The new hypothesis is assessed against every earlier observation. An original is removed only if the new one says all that matters in it (who, what, with what aim, each step; a lost detail such as an exact hour does not matter) and all the observations that supported it also support the new one. A proposal that covers no original, has no effect on the risk, or is clearly weaker than what it covers is withdrawn.
6. **A baseline that leads to the risk becomes a working hypothesis.** It was generated without seeing the others, so it still challenges them.
7. **The analyst decides.** Replacing an analyst’s hypothesis needs approval. A confirmation given to the old wording is shown as such and is not carried over. A new hypothesis that contains one the analyst rejected waits until they let it in: it is assessed, so that they can judge it, but nothing is built on it.
8. **Everything is recorded:** who did what, when, on what basis, and what it replaced.

## 3. Actions

Mistabra or the analyst can perform any action. The analyst can review every result, and Mistabra tests the analyst’s hypotheses exactly like its own.

| Action | Runs when | Writes | Must not see |
|---|---|---|---|
| Derive risks | Context is new or changed | Risk | – |
| Select relevant observations | An observation arrives | Relevant or not | – |
| Generate baseline hypotheses | An observation is relevant and no baseline accounts for it | Hypothesis | Working hypotheses, signals, `leads to` |
| Generate working hypotheses | An observation is relevant, or the analyst has an intuition | Hypothesis | Baselines |
| Link to risk | A hypothesis is new or changed | `leads to` | Signals; which type it is |
| Check against context | A hypothesis or the context is new or changed | `conflicts with` | Which type it is |
| Assess support | An observation is relevant, or a hypothesis is new or changed | `supports` | The risk, `leads to`; which type it is |
| Combine signals | A signal changes | Overall likelihood of the hypothesis | – |
| Refine or join | Several observations support the same or related hypotheses | A proposed replacement | – |
| Review | The analyst chooses | Status, corrections, approval | – |

Look-back is not a separate action: a new or changed hypothesis triggers “Assess support” on all earlier observations. A new working hypothesis also makes Mistabra look again at observations it set aside. One that comes back is assessed against every hypothesis, baselines included. Radars remain an internal aid to selection. They are written from the risk, never from the hypotheses.

## 4. Settings

| Setting | Variable | Default | Meaning |
|---|---|---|---|
| `signal_floor` | `MISTABRA_SIGNAL_FLOOR` | 0.2 | a signal weaker than this does not add up |
| `baseline_band` | `MISTABRA_BASELINE_BAND` | 0.2 | a hypothesis whose effect on the risk is weaker than this is a baseline |
| `max_earlier` | – | 60 | earlier observations shown beside a new one, where groups are looked for |
| `stands_out_margin` | `MISTABRA_STANDS_OUT_MARGIN` | 0.2 | how much stronger than its best baseline a hypothesis must be to stand out |

The journal records the values in force, so playback shows an earlier state with the numbers of its time.

## 5. Where it is in the code

| Part | File | Tested for |
|---|---|---|
| Entities and relationships | `mistabra/ontology/types.py` | |
| Combining signals | `combine.py` | the order of arrival never matters; an observation counts once |
| Working or baseline, trajectories, comparison | `state.py` | a baseline never changes the strength of another hypothesis |
| Audit trail and playback | `journal.py` | any earlier state is rebuilt exactly; the rules in section 2 hold for every event |
| What each action may see | `visibility.py` | what an action must not see is not in its input, and cannot change it |
| Assess support | `assess.py` | what the code does with any answer; the model itself is measured by `python -m testbed.support` |
| Generate hypotheses | `generate.py` | neither step sees what the other wrote; what repeats an existing hypothesis, a rejected one included, is not added again; a repeat says the same in all that matters, aim and course included |
| Link to risk, check against context | `link.py` | every pair is linked; a warning must quote a fact of the context (not a rule or a past record, which a hypothesis may well break) and never changes a strength |
| Refine, join, replace | `develop.py` | an original goes only when it is covered, an analyst's only with approval; a proposal that is no better is withdrawn |
| What happens when an observation arrives | `observe.py` | an irrelevant one stops there; a new hypothesis meets every relevant earlier observation, and brings back those set aside that bear on it, unless a person set them aside |

These are checked on random content in `tests/test_ontology.py`, not on chosen cases.

Two groups can share an observation. Then the stronger group counts, and of two equally strong ones the larger, so that no observation counts twice.

## Appendix: six scenarios tested by hand

This is Claude’s own reading of the scenario files. No model was run, and values are judgments. It tests whether each scenario can be **expressed**, not whether Mistabra would get it right.

| Scenario | How it is expressed | Result |
|---|---|---|
| Urban flood | The rain forecast and the deferred drain maintenance each weakly support “the drains can’t carry the coming rain”, both as conditions. Together they form one stronger signal. | Works. Needs rule 1. |
| Cold store | “Door left open” and “compressor B is failing” are joined. The door hypothesis is replaced. The compressor one stays, because the postponed service supports only it. | Works. Needs rule 5. (Expressible, but the model has not joined this chain in any live run so far.) |
| Chicago shipment | Vehicle type, range and distance are each 0 for “routed through Chicago”. As a group they are −1. | Works. Needs rule 1. |
| Burnt bread | Oven telemetry strongly weakens “thermostat malfunction”. The camera footage supports “baker error”. The bread already burnt is an observation; the risk is the outcome itself, “bread comes out burnt”. | Works, but all four causes lead to the risk, so there is no baseline. The independently generated ones compete as working hypotheses (rule 6). |
| Drug safety | The genotype and drug-interaction hypotheses are both supported and can both be true. Independent values allow this. | Works. “Regulatory action is warranted” is a judgment, so out of scope. |
| M&A due diligence | Objective: the acquisition pays off. “RouteAI takes the target’s customers” is supported, and its `leads to` is negative. | Works, now that `leads to` can be negative. “Fair value” is out of scope. |

