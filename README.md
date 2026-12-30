<p align="center"><img src="docs/assets/mistabra-banner.png" alt="mistabra — turning intuition into reasoning" width="100%"></p>

<p align="center"><b>Analyst co-pilot turning intuition into reasoning.</b></p>

Mistabra helps analysts turn scattered observations into well-founded hypotheses. A hypothesis may start from the
evidence or from an analyst's intuition that can't yet be explained. Either way, Mistabra builds the reasoning,
assesses it alongside baseline hypotheses, and keeps reassessing as new observations arrive.

> **Research preview (0.x).** The API may still change. The method is measured on synthetic cases only, not yet on
> real analyst work; see [Results](#results) and [Limitations](#limitations).
>
> This version holds two engines. The **present engine** is the default, and this page is about it unless it says otherwise. A
> **new engine**, built on a simpler ontology, is included as a preview: see [The new engine](#the-new-engine-preview).

## How it works: who does what

![How it works: observation sources feed Mistabra, which builds trajectories assessed alongside baseline hypotheses, turns the analyst's intuitions (Lambda signals and Lambda hypotheses) into reasoning; the analyst sends the mission, intuitions and decisions](docs/assets/how-it-works.png)

| | The analyst | Mistabra |
| --- | --- | --- |
| **Set up** | describes the mission: goals, documents, risks | works out what to watch for under each risk |
| **Observations arrive** | reviews them; adds a hypothesis or links an observation to one, with a reason or as an intuition | assesses each observation against all hypotheses, with its reasoning; for an intuition, works out the reasoning behind it |
| **Over time** | adds or drops hypotheses | combines weak signals, weakens contradicted hypotheses, proposes new ones, re-reads earlier observations against them |
| **Decide** | confirms or rejects, and says why | records who, when and why, alongside what it said at the time |

Mistabra proposes; the analyst decides.

## Three key ideas

**Weak signals count together.** Most observations mean nothing, and the few that matter often look unremarkable on
their own. Mistabra keeps weak signals, combines those that point to the same hypothesis, and looks for one mechanism
behind signals filed under different hypotheses. When a new hypothesis appears, it re-reads earlier observations
against it.

**Every hypothesis is assessed alongside baseline hypotheses, and Mistabra writes them itself.** Weighing competing
hypotheses is established practice, but the analyst usually chooses which alternatives to list, and the ones we don't
think of are the ones that trap us. For every hypothesis an observation supports, Mistabra adds baseline hypotheses:
everyday causes that could account for the same observation. A signal scores by how well the hypothesis fits the
observation: higher when it fits better than its baselines, lower when a baseline fits better. The baselines and their
fit are always shown, so the analyst sees what else could be true.

**A hypothesis may start from evidence or from intuition.** Mistabra proposes hypotheses from the observations, with
its reasoning, and the analyst can add their own with a `reason`. But experienced analysts often know more than they
can tell, so an intuition is welcome before it can be explained. What the analyst raises without a reason is marked
**Lambda**, and Mistabra works out the reasoning:

- *"This observation matters for hypothesis H, I can't say why."* A **Lambda signal**: Mistabra articulates what
  connects them, and how strongly.
- *"I suspect X, I can't say why."* A **Lambda hypothesis**: Mistabra re-reads earlier observations against it and
  assesses it like any other hypothesis.

The mark stays as the reasoning grows, so a reader can always tell where a hypothesis or a signal came from. What
Mistabra raises itself always comes with its reasoning and is never Lambda. Wherever a hypothesis starts, it is assessed
the same way.

## Terms

| Term | Meaning |
| --- | --- |
| Observation | one incoming piece of information (`Episode` in the code) |
| Risk | the outcome to prevent or detect |
| Hypothesis | a possible explanation that leads toward a risk |
| Signal | what in an observation links it to a hypothesis |
| Baseline hypothesis (baseline) | an everyday cause that could account for the same observation |
| Trajectory | observation → signal → hypothesis → risk, with its reasoning and a score |

## Why Mistabra

| | Chat assistant | ACH tools | Alerting rules | **Mistabra** |
| --- | --- | --- | --- | --- |
| Keeps weak signals and combines them | no | manual | thresholds | **yes** |
| Writes baseline hypotheses itself, every time | if asked | analyst lists them | no | **yes, always** |
| Looks beyond the hypotheses already held | no | no | fixed rules | **yes** |
| Accepts an analyst's intuition before it can be explained | ad hoc, if asked | no | no | **yes** |
| Records reasoning and decisions | no | partly | alert log | **yes** |

## Built for accountable work

- **Your data can stay with you:** Mistabra runs as a library in your environment and works with local models.
- **Every assessment can be traced:** the reasoning, the baseline hypotheses and the score are kept together.
- **Every decision is recorded:** who confirmed or rejected, when, and why.
- **Quality is tested openly:** the [testbed](docs/testbed.md) ships with the library, so you can run it on your own model.

## Quickstart

```bash
pip install -e ".[dev]"
cp .env.example .env              # provider, model, key (local models supported)
python examples/cold_store.py     # --offline runs it with a fake model: shows the flow, not the reasoning
```

```python
from mistabra.core import Core, Episode, Settings
from mistabra.casebook import Casebook

case = Casebook(Core(Settings.from_env()), mission, path="case.sqlite")   # mission: your documents and risks
h = case.add_hypothesis("Cold Room 2's controller loses power at night.", risk="spoilage")

# an observation arrives: Mistabra assesses it against every hypothesis
case.ingest(Episode(id="e1", text="Compressor service found all three units within spec."))

# an intuition: "this matters for h, I can't say why"
got = case.ingest(Episode(id="e3", text="A new night cleaning crew started in March; it works midnight to 4 a.m."),
                  hypothesis=h)
g = got.assessment.groups[0]
print(g.target.lambda_signal, g.target.signal, g.target.score)    # True (the analyst's intuition), the signal Mistabra wrote, its score
print([b.hypothesis.claim for b in g.baselines])                  # the baseline hypotheses assessed alongside it

case.confirm(got.trajectories[0], by="analyst", note="checked the socket")   # recorded with who, when and why
```

**The example** ([`examples/cold_store.py`](examples/cold_store.py)): a warehouse keeps losing chilled stock. The
analyst suspects the compressors or open doors. Eight observations arrive. Mistabra weakens both hypotheses and
proposes what nobody stated: the cleaners unplug Cold Room 2's controller at night to charge their scrubbers.

## The new engine (preview)

The new engine (`mistabra.ontology`) does the same job on a smaller foundation: four things and three relationships
between them. It works end to end, but the present engine stays the default until the weaknesses below are solved.

![Ontology map: observations support hypotheses, hypotheses lead to a risk or objective, hypotheses may conflict with the context, and risks are derived from the context](docs/assets/ontology-map.png)

- **supports** is the signal: how much one or more observations speak for (+) or against (−) a hypothesis.
- **leads to** is what the hypothesis, if true, does to the risk or objective. A hypothesis with no effect on it is a
  **baseline**: an everyday explanation. All others are **working** hypotheses.
- **conflicts with** warns that a hypothesis contradicts the context. It never rejects it.

**An example.** Six observations about a cold store, two working hypotheses and two baselines. Thicker lines are
stronger signals; blue supports, pink weakens. The values are illustrative.

![Evidence graph: six observations linked to two working hypotheses and two baselines; the working hypotheses lead to the risk that vaccine stock spoils](docs/assets/ontology-example.png)

**How it works.** Baselines and working hypotheses are written by steps that can't see each other's results. The step
that assesses them isn't told which is which, or what the risk is.

![Flow: the analyst adds context, observations and hypotheses; Mistabra selects, generates baseline and working hypotheses apart, assesses, combines, and proposes to refine or join; the analyst reviews](docs/assets/ontology-flow.png)

**Everything can be played back.** Each step is recorded with who, when and why, and any earlier state can be shown
again. Here Mistabra proposes to join two hypotheses (step 6), and the analyst approves (step 7). This is an
illustration, not a recorded run.

![Playback in eight steps: hypotheses appear, are supported or weakened, and two are joined with the analyst's approval](docs/assets/ontology-playback.gif)

### What is different

| | Present engine | New engine |
| --- | --- | --- |
| A signal's value | mixes the fit, the margin over the baselines and the closeness to the risk | only how much the observation speaks for or against the hypothesis |
| Baselines | written for one hypothesis; one that fits better lowers its score | hypotheses like any other; they never lower another one and are shown beside it |
| Several observations together | combined through the standing of a hypothesis | can also form one signal, when they show more together than apart |
| Several risks | a hypothesis belongs to one risk | a hypothesis can affect several, each differently |
| History | assessments and decisions are kept | any earlier state can be rebuilt |

### How well it works so far

Both engines on the same 14 synthetic scenarios, with the same model (Qwen 3.5 27B), on 2026-12-30. New engine: three
runs; present engine: one.

| | Present engine | New engine |
| --- | --- | --- |
| Causes found that the analyst missed, of 4 | 3 | 3 in every run |
| Refuted / supported hypotheses | 0.10-0.33 / 0.55-0.77 | 0.00-0.15 / 0.43-0.57 |
| Weak signals ranked above ordinary look-alikes, of 32 pairs | 28 | 27-31 |
| Control cases with a false alarm, of 4 | 0 | 0, 0 and 1 |
| Observations lost to failed model answers | 14 | 0 |
| Model calls / cost of a run | 573 / $0.93 | 892-924 / $0.81-0.89 |

**Not solved yet:** in cases with many observations, too many hypotheses end near the highest strength (0.80), so the
strength no longer ranks them. Long chains of causes are often found in parts and not joined. Details, and all checks
that failed: [spec, sections 8 and 9](docs/mistabra_ontology_spec_v4.md#8-measured).

```bash
python examples/ontology_cold_store.py     # --offline shows the flow without a model
```

## Where it fits

Incident and quality investigations, fraud and compliance, supply-chain disruption, threat intelligence: anywhere
observations pile up, most mean nothing, and the few that matter often matter only together.

## Architecture

Two layers, and the preview beside them:

- **`mistabra.core`** assesses one observation at a time and keeps no state ([spec](docs/mistabra_core_api_v3.md)).
- **`mistabra.casebook`** keeps the case between calls, re-reads earlier observations when a new hypothesis appears,
  and records the analyst's decisions (SQLite or in memory).
- **`mistabra.ontology`** is the new engine. It keeps its own journal and uses only the model access and settings of
  `mistabra.core` ([spec](docs/mistabra_ontology_spec_v4.md)).

Models: Anthropic, OpenAI, OpenRouter, or any OpenAI-compatible endpoint, including local servers (Ollama, vLLM,
llama.cpp) for data that must not leave your machine. Observations and mission documents are sent to the provider
you configure. Every model answer must fit a schema, and answers are cached by input.

## Results

These are the results of the present engine; those of the new one are [above](#how-well-it-works-so-far). Measured on the testbed on 2026-11-08 with Qwen 3.5 27B (reasoning) and Qwen 3.5 Flash (fast) through OpenRouter,
three independent runs. The cases are synthetic, written for the testbed; ranges are min-max over the runs.

| Capability | Measure | Result |
| --- | --- | --- |
| Separate signals from noise | labelled positives ranked above hard negatives (AUROC); false-signal rate | 0.98-1.0; 0 |
| Find the cause the analyst missed | 16 cases: same mechanism as the answer key / at least partly / reaching standing 0.5 | 11-14 / 15-16 / 9-10 |
| No false alarms | 6 control cases where nothing is missing: an established new cause | 0 in every run |
| Combine facts that only matter together | refuted vs supported analyst hypotheses (AUROC) | 1.0 |
| Combine weak signals | two weak observations reaching standing 0.4 together | 2 of 3 runs |
| Match instead of duplicating; stable under paraphrase; no build-up from noise | | pass in every run |

A full pass over the 38 scenarios takes about 10 minutes and 400 model calls; an irrelevant observation takes about
2 s, a relevant one about 15 s. How to run and extend the testbed: [docs/testbed.md](docs/testbed.md).

## Limitations

- **Synthetic evaluation.** The cases and answer keys were written by the developers. The numbers show whether a
  change helps or hurts; they do not show that the method is right on real work. A blinded evaluation with domain
  analysts has not been done yet.
- **Intuitions are checked, not yet measured.** The tests check that an analyst's intuitions are marked Lambda and get
  reasoning written for them; how often that reasoning is right has not been measured.
- **Run-to-run variance.** Hosted models are not reproducible even at temperature 0: the same case can be solved in
  one run and missed in the next.
- **Not probabilities.** Scores order things by strength; the bands (weak from 0.2, strong from 0.4) are a convention
  calibrated on a small labelled set.
- **Known failure patterns.** A vague hypothesis formed early can absorb later, more specific evidence; a
  routine-looking first clue may be missed until a hypothesis gives it meaning.
- **Cost grows with risks.** Each risk is checked against each observation separately.

## Responsible use

Mistabra is a reasoning aid for analysts investigating systems, processes and incidents. A score, a standing or an
articulated hypothesis is a prompt for human judgment, never evidence on its own, and never a basis for action
against a person. Do not use it to profile or monitor individuals or groups, or to infer anything about a person's
beliefs, identity or intentions from their ordinary behaviour.

## Documentation

- [API spec](docs/mistabra_core_api_v3.md): the core layer's single call, its inputs and outputs
- [Spec of the new engine](docs/mistabra_ontology_spec_v4.md) and [the design behind it](docs/ontology.md)
- [Testbed and code layout](docs/testbed.md): scenarios, metrics, how to run them, where things are

## License

[Apache License 2.0](LICENSE).
