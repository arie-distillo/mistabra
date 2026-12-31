<p align="center"><img src="docs/assets/mistabra-banner.png" alt="mistabra — turning intuition into reasoning" width="100%"></p>

<p align="center"><b>Analyst co-pilot turning intuition into reasoning.</b></p>

Mistabra helps analysts turn scattered observations into well-founded hypotheses. A hypothesis may start from the
evidence or from an analyst's intuition that can't yet be explained. Either way, Mistabra builds the reasoning,
assesses it alongside baseline hypotheses, and keeps reassessing as new observations arrive.

> **Research preview (0.x).** The API may still change. The method is measured on synthetic cases only, not yet on
> real analyst work; see [Results](#results) and [Limitations](#limitations).

## Who does what

![How it works: observation sources feed Mistabra, which builds trajectories assessed alongside baseline hypotheses, turns the analyst's intuitions (Lambda signals and Lambda hypotheses) into reasoning; the analyst sends the mission, intuitions and decisions](docs/assets/how-it-works.png)

| | The analyst | Mistabra |
| --- | --- | --- |
| **Set up** | describes the mission: context documents and risks | works out what to watch for under each risk |
| **Observations arrive** | adds a hypothesis, or links an observation to one, with a reason or as an intuition | assesses each relevant observation against all hypotheses, with its reasoning; for an intuition, works out the reasoning behind it |
| **Over time** | adds, rewords or drops hypotheses | combines weak signals, weakens contradicted hypotheses, raises new ones, proposes to refine or join them, looks again at earlier observations |
| **Decide** | confirms, rejects or approves | records who, when and why, and can show any earlier state |

Mistabra proposes; the analyst decides.

## What it is built on

Four things, and three relationships between them:

![Ontology map: observations support hypotheses, hypotheses lead to a risk or objective, hypotheses may conflict with the context, and risks are derived from the context](docs/assets/ontology-map.png)

- **supports** is the signal: how much one or more observations speak for (+) or against (−) a hypothesis.
- **leads to** is what the hypothesis, if true, does to the risk or objective. A hypothesis with no effect on it is a
  **baseline**: an everyday explanation. All others are **working** hypotheses.
- **conflicts with** warns that a hypothesis contradicts the context. It never rejects it.

**An example.** Six observations about a cold store, two working hypotheses and two baselines. Thicker lines are
stronger signals; orange supports, dashed red weakens. The values are illustrative.

![Evidence graph: six observations linked to two working hypotheses and two baselines; the working hypotheses lead to the risk that vaccine stock spoils](docs/assets/ontology-example.png)

## Key ideas

**Weak signals count together.** Most observations mean nothing, and the few that matter often look unremarkable on
their own. Mistabra keeps weak signals and combines those that support the same hypothesis. It also notices when
observations show more together than apart. When a new hypothesis appears, it is assessed against the earlier
observations, including those that had been set aside.

**Every hypothesis stands beside baselines, and Mistabra writes them itself.** Weighing competing hypotheses is
established practice, but the analyst usually chooses which alternatives to list, and the ones we don't think of are
the ones that trap us. Mistabra writes everyday explanations without seeing the hypotheses they will compete with. A
baseline never lowers another hypothesis. The two are shown side by side: the hypothesis *stands out*, is *not
distinguished*, or *a baseline does better*.

**A hypothesis may start from evidence or from intuition.** Experienced analysts often know more than they can tell,
so an intuition is welcome before it can be explained. What the analyst raises without a reason is marked **Lambda**,
and Mistabra works out the reasoning:

- *"This observation matters for hypothesis H, I can't say why."* A **Lambda signal**: Mistabra works out what
  connects them, and how strongly.
- *"I suspect X, I can't say why."* A **Lambda hypothesis**: Mistabra assesses it against every relevant observation,
  like any other hypothesis.

The mark stays as the reasoning grows, so a reader can always tell where a hypothesis or a signal came from. What
Mistabra raises itself always comes with its reasoning and is never Lambda.

## How it works

Baselines and working hypotheses are written by steps that can't see each other's results. The step that assesses them
isn't told which is which, or what the risk is.

![Flow: the analyst adds context, observations and hypotheses; Mistabra selects, generates baseline and working hypotheses apart, assesses, combines, and proposes to refine or join; the analyst reviews](docs/assets/ontology-flow.png)

A refined or joined hypothesis is first a proposal. It takes the place of an earlier one only if it says all that
matters in it and is supported by everything that supported it. An analyst's hypothesis is never replaced without
their approval, and what they rejected doesn't come back inside a longer hypothesis unless they let it in.

**Everything can be played back.** Each step is recorded with who, when and why, and any earlier state can be shown
again. Here Mistabra proposes to join two hypotheses (step 6), and the analyst approves (step 7). This is an
illustration, not a recorded run.

![Playback in eight steps: hypotheses appear, are supported or weakened, and two are joined with the analyst's approval](docs/assets/ontology-playback.gif)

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
- **Every value can be traced:** each signal and each link to a risk is kept with its reasoning and its author.
- **Every decision is recorded:** who confirmed, rejected or approved, when, and why. The record can't be edited.
- **Quality is tested openly:** the [testbed](docs/testbed.md) ships with the library, so you can run it on your own model.

## Quickstart

```bash
pip install -e ".[dev]"
cp .env.example .env                       # provider, model, key (local models supported)
python examples/cold_store.py     # --offline runs it without a model: shows the flow, not the reasoning
```

```python
from mistabra.core import Core, Settings
from mistabra.ontology import Journal, Observation, observe, study

core, case = Core(Settings.from_env()), Journal("case.sqlite")
case.add("context_set", by="maya", context={"version": "1", "documents": [{"id": "site", "text": "The pharmacy keeps ..."}]})
case.add("risk_set", by="maya", risk={"id": "spoil", "text": "Vaccines in the cold store spoil."})

# "I suspect this, I can't say why": no reason given, so it is marked Lambda
case.add("hypothesis_added", by="maya", hypothesis={"id": "H1", "text": "The door is left open during night deliveries."})
study(case, core.gw, ("H1",))

# an observation arrives: Mistabra does everything that follows from it
observe(case, core.gw, Observation(id="o1", source="cleaner", credibility=0.8, text="The door was ajar on Saturday morning."))

# "this one matters for H1, I can't say why": a Lambda signal
observe(case, core.gw, Observation(id="o2", source="rota", text="A new driver has the night route."), about=("H1",), by="maya")

now = case.state
print(now.strength("H1"), now.compare("H1", "spoil").label)     # how strong, and whether it stands out from the baselines
case.add("reviewed", by="maya", what="support", key=["H1", ["o2"]], status="confirmed", why="asked the driver")
print(case.timeline()[-1])                                      # who did what, when and why
```

## Where it fits

Incident and quality investigations, fraud and compliance, supply-chain disruption, threat intelligence: anywhere
observations pile up, most mean nothing, and the few that matter often matter only together.

## Architecture

- **`mistabra.ontology`** holds the method: the journal, the state that follows from it, and the steps that call a
  model ([spec](docs/mistabra_ontology_spec_v4.md)). Cases are kept in SQLite or in memory.
- **`mistabra.core`** provides the settings and the access to models.

Models: Anthropic, OpenAI, OpenRouter, or any OpenAI-compatible endpoint, including local servers (Ollama, vLLM,
llama.cpp) for data that must not leave your machine. Observations and context documents are sent to the provider
you configure. Every model answer must fit a schema, and answers are cached by input.

## Results

Measured on 2026-12-30 with Qwen 3.5 27B through OpenRouter, on 14 scenarios, in three independent runs. The scenarios
are synthetic, written for the testbed.

| Capability | Measure | Result, run by run |
| --- | --- | --- |
| Find the cause the analyst missed | same mechanism as the answer key, of 4 cases | 3, 3, 3 |
| Weaken what the facts refute | strength of 2 refuted / 2 supported hypotheses | 0.00-0.15 / 0.43-0.57 |
| Separate signals from noise | strong signals ranked above ordinary look-alikes, of 104 pairs | 104, 103.5, 104 |
| | weak signals ranked above ordinary look-alikes, of 32 pairs | 27, 31, 30.5 |
| No false alarms | control cases with a new strong hypothesis, of 4 | 0, 0, 1 |
| Join a long chain of causes | cold store: door, compressor and logger in one hypothesis | no, no, no |

A run takes about 30 minutes, 900 model calls and 0.85 dollars. The one false alarm is a correct join of the
analyst's own hypotheses with one more fact; it counts by the rule set in advance. Details:
[spec, section 8](docs/mistabra_ontology_spec_v4.md#8-measured). How to run and extend the testbed:
[docs/testbed.md](docs/testbed.md).

## Limitations

- **Synthetic evaluation.** The cases and answer keys were written by the developers. The numbers show whether a
  change helps or hurts; they do not show that the method is right on real work. A blinded evaluation with domain
  analysts has not been done yet.
- **Strength is an order, not a probability,** and with many observations it ranks poorly: supporting signals keep
  adding up, so many hypotheses, broad ones included, end near the highest value of an unreviewed one (0.80).
- **Long lists.** The largest scenario (31 observations) ends with 14 to 20 working hypotheses, some of them overlapping.
- **Long chains of causes** are often found in parts and not joined.
- **An ordinary look-alike can score.** Strong but non-violent criticism was rated a weak signal for an attack.
- **Run-to-run variance.** Hosted models are not reproducible even at temperature 0: the same case can be solved in
  one run and missed in the next.
- **Not measured yet:** how often the reasoning written for an intuition is right, how stable values are when an
  observation is reworded, and whether a request hidden in an observation can change its value.
- **Risks are written by the analyst.** Deriving them from the context is not built yet.

## Responsible use

Mistabra is a reasoning aid for analysts investigating systems, processes and incidents. A signal, a strength or an
articulated hypothesis is a prompt for human judgment, never evidence on its own, and never a basis for action
against a person. Do not use it to profile or monitor individuals or groups, or to infer anything about a person's
beliefs, identity or intentions from their ordinary behaviour.

## Documentation

- [Spec](docs/mistabra_ontology_spec_v4.md): what Mistabra keeps, how to call it, its rules, and what was measured
- [Design](docs/ontology.md): the reasons behind the ontology and the actions
- [Testbed](docs/testbed.md): scenarios, metrics, how to run them, where things are

## License

[Apache License 2.0](LICENSE).
