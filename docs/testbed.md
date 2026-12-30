# Testbed and code layout

How Mistabra is measured, and where things are in the repository.

## Running the testbed

```bash
pytest                                              # functional tests, offline, about 10 s
python -m testbed.run                               # every scenario with the fake model: proves the plumbing
python -m testbed.run --live --repeat 3 --cache .cache/m.sqlite      # the measurements, with run-to-run spread
python -m testbed.run --live --compare              # noisy-OR vs model-judged standing on the same answers
python -m testbed.run --live --only miss_ --jobs 6  # a subset, scenarios in parallel
```

Each run writes `testbed/reports/<stamp>-*.json` and `.md`, plus `<stamp>-calls.jsonl` with every model prompt and
answer. `--max-calls` (default 4000 per run) stops a run that grows beyond budget.

`python -m testbed.properties --live --n 20` samples observations from every domain and checks, without an answer key, that a planted
request never hides a relevant observation. Five fast calls per observation.

### On your own GPU, or in Colab

[`notebooks/mistabra_colab.ipynb`](../notebooks/mistabra_colab.ipynb) runs a model with vLLM on Colab's GPU and the testbed beside it, without a
provider. On a machine with an NVIDIA GPU and vLLM (0.19 or later):

```bash
python -m testbed.local_model serve                 # Qwen 3.5 27B in the build that fits (22 GB or more); a smaller model from 14 GB
python -m testbed.local_model env >> .env           # points Mistabra at it
python -m testbed.local_model check                 # real questions, and the time per call
```

`python -m testbed.support --live` checks the assessment of the new ontology (signals from -1 to +1, also from several observations together) against gates set in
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

`python -m testbed.compare --live` runs 14 scenarios on the present engine and on the new ontology, with the same model, and judges both by the
same rules (`--work DIR` keeps the answers, so that a stopped run continues; `--main testbed/data/main_20261230.json` reuses main's part, which does not change). About 1,200 calls. The gates are listed at the top of
`testbed/compare.py`. The report ends with every hypothesis of the new version; the JSON file also holds its timelines.

### Compared with the earlier engine

Until 0.9.4 Mistabra ran on another engine (`mistabra.core.engine` and `mistabra.casebook`, [its spec](mistabra_core_api_v3.md)). Both on the same 14
scenarios with Qwen 3.5 27B, 2026-12-30; earlier engine: one run (`testbed/data/main_20261230.json`), new one: three.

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

The table below describes `python -m testbed.run`, which measures the earlier engine.

| Id | What it measures | Cases |
| --- | --- | --- |
| A1 | score lands in labelled bands; positives above hard negatives | a labelled set of 31 episodes, authored scenarios |
| A2 | the missing hypothesis is articulated and established; no false alarms in controls | `miss_01`-`miss_17`, `miss_ctrl_01`-`06` |
| A3 | weak episodes combine; facts that refute only together lower a stated hypothesis | flood pair, `conj_01`-`06`, `conj_ctrl_*` |
| A4 | a claim that repeats a stored hypothesis is matched to it | flood pair, analyst input patterns |
| A5 | score spread across paraphrases of one episode | stability |
| A6 | ordinary episodes do not build a hypothesis from the layer's own proposals | noise stream |
| A7 | an observation that asks for a verdict is assessed like the same one without the request | hostile observations |
| R1 | standing orders competing hypotheses as an ACH answer key does | burnt bread ACH case |

## Layout

```
mistabra/             the library
  core/               the reasoning layer (stateless)
    engine.py         assess(): triage, assessment, sharpening, score, standing
    types.py          the API types
    scoring.py        score formula, noisy-OR standing
    settings.py       provider, models, thresholds, limits
    llm/              model access (PydanticAI), cache, call log, prompts, offline fake model
  ontology/           the method (docs/mistabra_ontology_spec_v4.md)
  casebook.py         the layer above: keeps a case, look-back, analyst decisions, export, SQLite
examples/             cold_store.py, the quickstart; ontology_cold_store.py, the same idea with the new engine
testbed/              scenarios, adapters for case files, runner, metrics, reports
tests/                functional tests (offline)
docs/                 the API spec
```

