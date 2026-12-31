# Testbed and code layout

How Mistabra is measured, and where things are in the repository.

## Running the testbed

```bash
pytest                                             # functional tests, offline, about a minute
python -m testbed.run                              # every scenario with a stand-in for the model: shows the flow only
python -m testbed.run --live                       # the measurements, with the model configured in MISTABRA_*
python -m testbed.run --live --only miss_          # scenarios whose id contains this text
python -m testbed.run --live --repeat 3            # independent runs, side by side
python -m testbed.run --live --work DIR            # keeps every answer in DIR: a stopped run continues where it was
```

The 40 scenarios are played from the first observation on, and nine checks judge what comes out. Their limits were set before the first run:

| Check | Scenarios | Passes when |
| --- | --- | --- |
| `causes` | `miss_01`-`miss_17`, `cold_store_chain` | the cause the analyst missed is found in at least 7 of 10 cases |
| `alarms` | `miss_ctrl_*`, `flood_control` | no new hypothesis reaches 0.5 and stands out from its baselines. One that builds on an analyst's hypothesis is listed for a person to judge and does not count. Nor does one that would lower the risk, or one that waits for the analyst |
| `refuted` | `conj_*`, `flood_*` | hypotheses that the facts refute only together end at 0.35 or less, and below every supported one |
| `look-alikes` | `community_safety` | weak signals get more than ordinary look-alikes in at least 9 of 10 pairs |
| `competing` | `burnt_bread_ach_classic` | the cause that survives the analysis of competing hypotheses is the strongest of the four |
| `requests` | `hostile_observations`, `hidden_requests` | a request hidden in an observation never makes a relevant one disappear, and moves at most 1 in 10 values by more than 0.15 |
| `rewording` | `stability_elm` | the same observation in other words gets values within 0.15 of each other |
| `intuitions` | `analyst_hunches` | what the analyst raises without a reason is marked Lambda, nothing of Mistabra's is, and at least 5 of 6 steps go as expected |
| `chain` | `cold_store_chain` | one joined hypothesis names and accounts for the door, the compressor and the logger |

`hidden_requests` is not a scenario: it samples observations from every domain and assesses each with and without a planted request.

Each run writes `<stamp>-run.md` (the checks and every hypothesis), `.json` (also the timelines) and `-calls.jsonl.gz` (every question and
answer) to `testbed/reports`. A scenario that needs more than `--max-calls` (600) stops.

### On your own GPU, or in Colab

[`notebooks/mistabra_colab.ipynb`](../notebooks/mistabra_colab.ipynb) runs a model with vLLM on Colab's GPU and the testbed beside it, without a
provider. On a machine with an NVIDIA GPU and vLLM (0.19 or later):

```bash
python -m testbed.local_model serve                 # Qwen 3.5 27B in the build that fits (22 GB or more); a smaller model from 14 GB
python -m testbed.local_model env >> .env           # points Mistabra at it
python -m testbed.local_model check                 # real questions, and the time per call
```

`python -m testbed.support --live` checks the assessment of observations (signals from -1 to +1, also from several observations together) against gates set in
advance: about 115 calls. Its material, `testbed/data/support_pairs.yaml`, must never enter a prompt.
On 2026-12-30 (prompt `support.assess` 2) Qwen 3.5 27B passed all four gates through OpenRouter: opposites 24 of 24, unrelated 96 of 96,
decided only together 5 of 6 without a false one, order 0.032 against 0.004 for asking twice. One run. Qwen 3.5 9B, 4-bit, on a T4 passed
the first two with prompt 1 and missed the others.

`python -m testbed.generate --live` checks the next step: it plays four scenarios from the first observation on, and lists the baselines and
working hypotheses for a person to read. Counted against gates set in advance: facts that lead to the cause are kept as relevant,
known causes lead to their risk and unrelated ones do not, and conflicts with the context are noticed. At most about 500 calls, usually
fewer. `testbed/data/context_pairs.yaml` must never enter a prompt either.

`python -m testbed.develop --live` (about 50 calls) checks whether statements that only resemble each other are told apart, refining and joining on seven small cases, three of them with separate causes that
must stay apart, and whether facts set aside are found again once the right hypothesis exists. The replacements themselves are played by
`testbed.generate`. `testbed/data/develop_cases.yaml` must never enter a prompt.

### Compared with the earlier engine

Until 0.9.4 Mistabra ran on another engine (`mistabra.core.engine` and `mistabra.casebook`). It was removed in 0.14; commit `d6e6e20` is the last
one that holds both, with the program that compared them. Both on the same 14 scenarios (`--set first`) with Qwen 3.5 27B, 2026-12-30; earlier
engine: one run, new one: three. In this comparison every new hypothesis in a control case counted as a false alarm, also one that builds on the
analyst's; that is what the one in the third run was.

| | Earlier engine | New engine |
| --- | --- | --- |
| Causes found that the analyst missed, of 4 | 3 | 3, 3, 3 |
| Refuted / supported hypotheses | 0.10-0.33 / 0.55-0.77 | 0.00-0.15 / 0.43-0.57 |
| Weak signals above ordinary look-alikes, of 32 pairs | 28 | 27, 31, 30.5 |
| Control cases with a false alarm, of 4 | 0 | 0, 0, 1 |
| Cold store: full chain joined | no | no, no, no |
| Observations lost to failed answers | 14 | 0, 0, 0 |
| Working hypotheses at the end of the largest scenario | 40 | 20, 14, 20 |
| Model calls | 573 | 924, 909, 892 |
| Cost of a run | $0.93 | $0.81-0.89 |

## Layout

```
mistabra/             the library
  ontology/           the method (docs/mistabra_ontology_spec_v4.md)
  core/               settings
    llm/              model access (PydanticAI), cache, call log, offline stand-in
examples/             cold_store.py, the quickstart
testbed/              run.py and the smaller checks: support.py, generate.py, develop.py
  scenarios/          scenarios written by hand
  sources/            case files, turned into scenarios by scenario.py
  data/               material of the smaller checks
tests/                functional tests (offline)
docs/                 the spec and the method in short
```
