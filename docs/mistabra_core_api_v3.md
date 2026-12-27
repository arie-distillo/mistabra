# Mistabra Core — Conceptual API

Analyst's co-pilot that turns intuition into reasoning · Layer specification v3 · 5 November 2026

Supersedes v2. One call, `assess`, takes one episode with any part of its trajectory, completes what is missing, and assesses it against its alternatives — on its own, and together with what is already attached to the same hypothesis. Changes from v2 follow the review of 5 November: one episode per call; combination through shared hypotheses; all trajectories in the operational context; Lambda defined by how an element came to be.

## 1. What this layer is

Mistabra Core is the reasoning layer. Given what the mission cares about, what is currently believed, and an episode — with or without the analyst's own reading of it — it returns trajectories from the episode to hypotheses and risks, each assessed against its baseline alternatives.

The layer is defined by this API. Its implementation (Python library, LLM-based agent, fine-tuned model, or a combination) is a later decision and may change without changing the API.

## 2. Boundary

| In this layer | In another layer |
| --- | --- |
| Completing a partial trajectory: articulating the signal, finding or proposing the hypothesis, finding the risk | Authoring the mission context; deriving risks |
| Assessing each trajectory against its baselines | Storing hypotheses and every trajectory raised, with status |
| Weighing an episode together with the trajectories already attached to its hypothesis | Accepting, editing or rejecting hypotheses; confirming or rejecting trajectories |
| Reusing stored hypotheses and baselines; matching articulated claims to them | Deciding what enters the operational context |
| Proposing new hypotheses and baselines; writing the reasoning for the analyst's intuitions (Lambda) | Alerting, dashboards, analyst workflow, access control |
| Radars, as an internal efficiency device | Audit storage and verification |
| Provenance of every assessment | |

The layer reads both contexts and writes neither. Everything it creates — signals, trajectories, new hypotheses, new baselines — is returned; the other layer decides what to keep.

## 3. Concepts

### 3.1 Mission context

What the analyst or organization gives the system to define the mission. Changes rarely and deliberately; versioned.

| Item | Content |
| --- | --- |
| Documents | goals, rules, organization, sources and their credibility, history and past cases — free text, any number of documents |
| Risks | `id`, sentence, polarity (`negative`: to prevent \| `positive`: to achieve), status (`active` \| `retired`) |
| Version | a version id; every change to documents or risks produces a new version |

Risks are derived from the documents by another layer and stored here; this layer never derives risks on its own.

### 3.2 Operational context

What the system and analyst currently believe. Changes during work, after almost every assessment; may be scoped to a case or investigation, archived or reset without touching the mission.

| Item | Content |
| --- | --- |
| Hypotheses | `id`, `version`, `risk_id`, claim, entities, `author` (`analyst` \| `system`), `role` (`primary` \| `baseline`), `lambda` (true when it is an analyst's intuition, section 3.4), `reason` (the analyst's, if given), `status` (`proposed` \| `open` \| `supported` \| `rejected`) |
| Relations | `baseline_of(B, H)`: B is a baseline hypothesis: an everyday explanation of an observation that supports primary H. One baseline may compete with several hypotheses |
| Observations | the original text of every episode that mattered to a risk, per risk (section 5.3a) |
| Trajectories | every trajectory raised and kept by the other layer, in the shape of `AssessedTrajectory` (section 4.3), each with `status` (`proposed` \| `confirmed` \| `rejected`) |

The other layer keeps trajectories even when weak, and keeps proposed hypotheses with status `proposed`: combination across episodes (section 5.5) works only on what is kept. Confirmed trajectories also serve as **precedents**: worked examples of how this mission reasons. Trajectories an organization wants to keep beyond a case are promoted by the other layer into mission documents.

Episodes themselves are not part of the operational context; trajectories carry their `episode_id` and the extracted signal.

### 3.3 Trajectory elements

**Episode** — one unit of external data: `id`, text, source and its credibility, occurrence (instant, range or unknown).

**Signal** — what in the episode is relevant to a hypothesis: structured content (actor, behaviour, target, means, time, modifiers, entities, one-sentence summary).

**Hypothesis** — a claim about the world that, if true, connects the signal to the risk.

**Risk** — as in mission context.

**Trajectory** — episode → signal → hypothesis → risk, with the reasoning that connects them.

**Baseline trajectory** — the same episode leading to a baseline hypothesis and ending in an ordinary outcome.

### 3.4 How an element came to be, and Lambda

Every signal and hypothesis in an output carries its `origin` (v3.3: was `source`, which already names where an episode comes from):

| Element | `given` | `predefined` | `articulated` |
| --- | --- | --- | --- |
| Signal | the analyst wrote it | one of the layer's radars asked for exactly this | neither: the layer put it into words |
| Hypothesis | the analyst or caller named it | matched to a stored hypothesis | neither: a new hypothesis the layer proposes |
| Risk | the caller named it | always: risks are stored | never |

**Lambda is the analyst's intuition** (v3.4, 3 December 2026; before, Lambda meant "articulated by the layer"). It marks
what an analyst raised *without a reason*: sensed, not yet explained. Turning it into reasoning is the layer's job — the
motto — and the element keeps the mark as the reasoning grows, so the reader sees where it came from.

- **Lambda signal** (`lambda_signal` on a trajectory): the analyst connected this episode to a
  hypothesis without a `reason`. "This matters for H, I can't say why": the layer writes out the connecting signal. Naming
  *what* the signal is without saying *why* it matters for H is still an intuition.
- **Lambda hypothesis** (`is_lambda` on a stored hypothesis, `lambda_hypothesis` on a trajectory): an analyst's hypothesis
  given without a reason, and any refinement the layer makes of one (§5.2b): sharpening an intuition does not stop it being
  the analyst's.
- **A signal always belongs to a hypothesis** (v3.10, 27 December 2026). A signal draft given without a hypothesis is the
  analyst's remark on what matters in the episode; a risk given alone is a question. In both cases the layer finds or
  proposes the hypothesis and makes the connection, with its reasoning, so the resulting signal is not Lambda. The
  hypothesis keeps its own mark.
- **Not Lambda:** anything given with a reason; anything the layer raised itself — a signal it found on a stream (radar or
  not), a new hypothesis it proposes (§5.4), a refinement of a hypothesis that is not Lambda — since the layer always
  gives its reasoning; baselines, ever; and the other layer's look-back re-reads (`lookback: true`), which nobody pointed.

`TrajectoryInput.reason` carries the analyst's reason; when given it is passed to the model as `analyst_reason`. Never a
bare "Lambda".

## 4. The call

```
assess(mission, operational, trajectory, *, scope="given", detail="full") -> Assessment
```

### 4.1 Input trajectory

| Element | Required | Form |
| --- | --- | --- |
| `episode` | yes, exactly one | episode record |
| `signal` | no | a draft: content fields and/or a free-text note of what matters |
| `hypothesis` | no | a reference (`id` in operational context) or a draft (free-text claim) |
| `risk` | no | a reference (`id` in mission context) |

Elements provided by the caller are **given**: the layer assesses them and never replaces them. Elements not provided are completed by the layer, as `predefined` or `articulated`.

### 4.2 The eight input patterns

| # | Given | The layer completes | Typical use |
| --- | --- | --- | --- |
| 1 | E | signal, hypothesis, risk — every reasonable trajectory to any active risk | stream of incoming episodes |
| 2 | E, S | hypothesis, risk | analyst: "this matters, I don't know what it means" |
| 3 | E, H | signal, risk (the hypothesis's own risk if stored; derived if a draft) | analyst: "this bears on H, I can't say how" |
| 4 | E, R | signal, hypothesis | "does this bear on risk R?" |
| 5 | E, S, H | risk | analyst's intuition, with the hypothesis |
| 6 | E, S, R | hypothesis | analyst's remark on what matters, with the risk |
| 7 | E, H, R | signal | checking a known path |
| 8 | E, S, H, R | nothing — assess only | the analyst's full trajectory |

When given elements do not fit together — a stored hypothesis belongs to another risk than the one given, or the signal does not appear in the episode — the layer returns the group with an `inconsistency` note and does not alter the given elements.

### 4.3 Output

```
Assessment:
  groups:     [AssessmentGroup]     # empty: the episode bears on no active risk
  new_baselines: [NewBaseline]      # {risk_id, claim, ordinary_outcome}: to add to the risks' baselines (section 5.3a)
  relevant_to: [risk_id]            # the risks the episode matters to: keep it as an observation of each
  provenance: Provenance

AssessmentGroup:
  target:     AssessedTrajectory    # role primary
  baselines:  [AssessedTrajectory]  # role baseline; the baseline hypotheses
  standing:   Standing              # section 5.2
  inconsistency: str | None

AssessedTrajectory:
  episode_id
  signal:     {content, origin: given | predefined | articulated}
  hypothesis: HypothesisRef
  risk:       {risk_id, origin: given | predefined}
  score:      [0, 1]                # the episode in isolation, section 5.1
  reach:      [0, 1]                # how far along the path to the risk the episode sits
  fit:        [0, 1]                # how well the episode supports the hypothesis
  missing:    [str]                 # information that would change the assessment
  rationale:  str                   # omitted when detail="scores"
  ordinary_outcome: str | None      # baselines only
  stance:     supports | weakens     # weakens: counter-evidence against the hypothesis (v3.1)
  lambda_signal:     bool           # the analyst connected the episode to the hypothesis without a reason (§3.4)
  lambda_hypothesis: bool           # the hypothesis is an analyst's intuition, or a refinement of one (§3.4); never a baseline

HypothesisRef:
  origin: given | predefined | articulated
  given:        {id, version} or {claim}
  predefined:   {id, version, match_confidence}
  articulated:  {claim, entities}
  status: proposed | open | supported | rejected         # of the stored hypothesis, if any

Standing:
  value:      [0, 1]                # the hypothesis given all attached trajectories and this one
  without:    [0, 1]                # the same, without this episode
  delta:      value - without       # what this episode adds
  used:       [{trajectory_id, status, weight}]
  rationale:  str                   # omitted when detail="scores"
```

### 4.4 Options

`scope` — which hypotheses the layer may report when the caller gave a hypothesis or a risk:

- `given` (default): only groups consistent with the given elements — with a given hypothesis, exactly one group; with a given risk, groups under that risk.
- `open`: also any other group the episode supports, under any active risk. The groups for the given elements come first.

With nothing given beyond the episode or the signal (patterns 1 and 2), `scope` has no effect.

`detail` — how much to return:

- `full` (default): everything in section 4.3.
- `scores`: the same groups, with every `rationale` omitted. For streams: call with `scores`, then again with `full` for the groups worth reading. Both calls return identical values for identical inputs.

## 5. Semantics

### 5.1 Score: the episode in isolation

`score` of a primary trajectory answers: *how much does this episode, on its own, support this hypothesis against its baselines?*

- `0`: irrelevant to the hypothesis; `1`: the risk-bearing behaviour itself, with no baseline hypothesis that fits.
- A hypothesis that fits the episode well scores well even when a baseline fits equally well; it scores higher when it fits better than its baselines, and lower when a baseline fits better.
- Independent of every other trajectory in the operational context. This keeps it comparable from one episode to the next and protects it from the layer's own earlier guesses.
- Independent across groups: scores do not sum to anything; one episode may support several hypotheses strongly, or none.
- Relative within a group: computed from the primary's `fit` against the best baseline's `fit`, its `reach`, signal specificity and source credibility. The function is documented, deterministic given those values, and the same for every implementation of this API version.
- A baseline trajectory's `score` is its own `fit`, reported so the analyst can see what the primary was weighed against.

Every hypothesis an episode supports is scored against the same baselines (§5.3a), so their scores for that episode are comparable. When no baseline is left to compare with, the hypothesis gets no advantage: it scores as if one fitted equally well.

### 5.2 Standing: the hypothesis given everything attached

`standing.value` answers: *how well is this hypothesis supported, against its baselines, by all trajectories attached to it plus this one?* It is where individually weak episodes combine.

- The layer judges the attached trajectories jointly, not by summing scores: two weak trajectories may together make the hypothesis likely, and two strong ones may be the same fact reported twice.
- Trajectories are weighted by status: `confirmed` fully; `proposed` less (a documented weight below 1); `rejected` not at all — the analyst judged that episode does not support the hypothesis — but listed in `used` so the exclusion is visible.
- `without` is the standing computed the same way but without this episode; `delta` is what this episode adds. A small `score` with a large `delta` is the signature of a weak signal that matters in combination.
- `value` is judged as an update of `without`: a supporting trajectory never lowers standing, a weakening one never raises it (v3.1, reference implementation: the judge sees `without`; if it fails to lower standing on counter-evidence, standing is damped as in the noisy-OR baseline).
- Standing is returned for every group, including a new hypothesis (then `without` is 0 unless earlier trajectories match it).

Two safeguards against the system talking itself into a hypothesis: `score` never uses other trajectories, and `proposed` trajectories — the layer's own unconfirmed outputs — carry reduced weight in standing.

### 5.2a Counter-evidence (v3.1)

An episode can make a stored hypothesis less likely — "the drains were cleared last week" against "uncleared drains will flood the
lower districts". For every stored hypothesis of the risk the layer states a stance: supports, weakens or unrelated. A weakening
episode is returned as a trajectory to that hypothesis with `stance: weakens` and `score` 0; it is kept like any other trajectory,
and standing weighs it as evidence against the hypothesis. Without this, counter-evidence would be judged irrelevant and dropped,
and a hypothesis could only ever gain standing.

How much a weakening episode takes away depends on how strongly it contradicts the hypothesis (v3.6). Its `fit` says how
consistent the hypothesis still is: 0–0.1 rules the mechanism out (a decisive inconsistency, as in ACH), 0.2–0.4 makes it
clearly less likely, 0.5–0.7 only cuts against a detail. The reference noisy-OR keeps `1 − weight × (1 − fit)²` of the
standing per weakening trajectory: a confirmed decisive one eliminates, a mild proposed one costs a few percent.

### 5.2b Anchored standing and refinement (v3.2)

- **Anchored standing.** A hypothesis in the operational context may carry `standing`: the value the layer last reported for
  it, kept by the other layer. When present (and evidence with weight is attached), it is `without` for the next episode, and
  the layer judges only the change. The other layer clears it whenever the status of attached evidence changes (an analyst
  confirms or rejects a trajectory), so the next call re-judges from the evidence. Without it, standing is re-judged from
  scratch on every episode and drifts between consecutive calls.
- **Refinement.** When an episode, read with a held hypothesis's evidence, shows that its mechanism is different in a way that
  matters — not merely more detail — the layer articulates the corrected mechanism as a new hypothesis with `refines` set to
  the held one's id, and still gives the held one its own verdict. Both are returned; the other layer may keep both, or retire
  the held one. A stored hypothesis keeps `refines` so the lineage is visible.
- **Supersession (v3.6).** The reference Casebook retires the layer's own hypothesis when it is refined: the parent gets status
  `superseded` (recorded as a decision by `mistabra`) and is no longer held, joined or shown; a claim that restates it lands on
  its refinement. An analyst's hypothesis is never retired by the layer and stays held beside its refinement. A refinement
  counts the trajectories of its whole lineage. Keeping every version held had produced chains of near-identical claims (14 in
  one case) that joins then combined again. Joins never combine a hypothesis with its own lineage.
- **One live refinement (v3.9).** A refinement of a hypothesis that already has a live refinement refines that one instead (and supersedes it if the layer wrote it): each hypothesis has one current form.
- **Decisions reach dependents (v3.9).** Confirming or rejecting a trajectory recomputes the standing of its hypothesis and of every held hypothesis that inherits its evidence (`Casebook.restand_affected`).
- **Claim check (v3.7, §5.2d).** Every claim the layer writes (new, revised, sharpened, joined) is checked before it is
  kept, in a separate `claim.check` call on the fast tier: each concrete particular it names (actor, object, place, time,
  quantity, action, motive) must be stated by a source (the episode, a fact on file under the risk, the mission
  background), and no source may contradict it. A conjectured link between stated particulars is allowed. A failed claim
  is dropped; a failed sharpening does not happen, so the hypothesis it would have superseded stays held.
  `Settings.claim_check` (default on).
- **Sharpening.** Once a held hypothesis has `sharpen_after` (3) supporting facts including this episode, and has no
  refinement yet, the layer asks one question: do the facts together show a more specific mechanism than the claim states?
  A sharper claim is returned as a refinement. A refinement's standing counts its parent's trajectories as well as its own:
  the facts that made the layer sharpen the claim support it too.
- **Neutral.** When the analyst gives a hypothesis and the episode does not bear on it, the group is still returned (the
  analyst asked) with `stance: neutral`, `score` 0 and standing unchanged; standing ignores neutral trajectories. Before this,
  the only answers were supports or weakens, and routine details were forced into counter-evidence.
- **Ceiling without confirmation.** While nothing attached to a hypothesis is confirmed by the analyst (and the analyst did not
  submit this trajectory), standing stays at or below 0.8 (`unconfirmed_cap`): the upper range means confirmed, and the
  layer's own proposals must not talk it there.
- **Score stays isolated.** The layer shows the model a held hypothesis's evidence so that it can see whether an episode bears
  on it, but `fit` and `reach` — and so `score` — rate the episode alone. Combining evidence is standing's job.

### 5.2c Radars come from the risk, not from hypotheses (v3.3)

Radars are derived from a risk and the mission documents only, never from the hypotheses currently held: radars shaped
by current hypotheses look only where the analyst already looks, and miss the episodes that point to a new
hypothesis. The held hypotheses still make the layer more sensitive, through a separate path: an episode is relevant
if it answers a radar, OR bears on a held hypothesis, OR could be a step toward the risk. Hypotheses can add
relevance, never remove it. Radars are therefore fixed per mission version and risk.

### 5.2d What score and standing are, and are not

Score and standing are ordered strengths for the analyst, on a 0-1 scale with documented bands; they are not
probabilities. Neither is calibrated against observed frequencies: noisy-OR combines scores as if they were independent
probabilities, and judged standing is a model's reading. Calibration against expert judgments on representative data
is future work; until then, read them as "stronger than" / "weaker than", and the bands as a convention.

### 5.3 Reuse of stored hypotheses and baselines

- The layer matches every articulated claim against the stored hypotheses of the relevant risk — including `proposed` ones — and reuses a match when it is the same claim, reporting `match_confidence`. Returning `articulated` for a claim a stored hypothesis already expresses is a defect and is measured (section 8).
- Baselines belong to the risk (§5.3a) and are reused by id.
- Rejected hypotheses are never articulated again. If the episode supports a rejected hypothesis, the group is returned with `status: rejected`, under `scope="open"` or when that hypothesis was given.

### 5.3a Baselines: written blind, and rated like any hypothesis (v3.14, 27 December 2026)

The same principle as for radars (§5.2c): what is meant to widen the view must not start from what is already believed. And the
other way round: a good everyday explanation must not make the layer stop seeing a weak signal.

- **One set per risk.** A baseline is an everyday explanation which, if true, means that the observation does not lead to the risk.
  That makes it an alternative to any hypothesis under the risk. The risk must therefore be the outcome event itself: under "it
  recurs because its real cause is not identified", naming the real cause would look reassuring.
- **Hypotheses are judged without the baselines.** The assessment decides which hypotheses the episode supports or weakens, and
  why. It does not see the baselines. While one call judged both, a well-fitting baseline turned a hypothesis the episode did
  support into "unrelated", and the signal was lost.
- **Baselines are written without the hypotheses.** Only when the episode supports a hypothesis, and unless triage found a baseline
  on file that explains every notable fact of the episode (`covered_by`), `baselines.update` adds at most `max_baselines` entries.
  It sees the risk, the background, the original texts of the risk's observations and its baselines; no hypothesis, signal,
  remark or reason.
- **All are rated in one unlabelled list.** `explanations.rate` gets the supported hypotheses and the risk's baselines together, in an
  order that says nothing, without being told which is which or what the risk is. For each it states what is shown and what is
  assumed, then `fit`. Two calls sharing one written scale did not give one scale: baselines got 0.2 where a hypothesis resting on
  as much assumption got 0.5. The list is rated twice, in opposite orders, and the fits averaged: reversing it moved more than a
  quarter of the ratings by a step, far more than asking the same question again.
- **Compared in code.** Every hypothesis the episode supports is scored against the same ratings (§5.1). A hypothesis cannot declare
  a baseline irrelevant; only one with the same wording is not weighed against it.

The other layer keeps `Assessment.new_baselines`, and the text of every episode that mattered to a risk
(`Assessment.relevant_to` -> `OperationalContext.observations`), whether or not a hypothesis was supported. Signal summaries
would not do for the update: they were written with the hypotheses in view. An episode re-submitted for another hypothesis gets no
new baselines, but it is rated again, so that hypothesis and baselines are compared within one answer.

What the code guarantees for every case (who sees what, the same ratings for all, no rejected baseline) is tested with random
content. What depends on the model can only be sampled: `testbed.properties` checks it on observations from every domain, without
an answer key.

Limits. The baselines are independent of the analyst's thinking and of the layer's own hypotheses, not of the model: they share its
blind spots. What they say never depends on the hypotheses; whether they are asked for does, and so does which observations
count as relevant. A rater may still guess from the wording which explanation is a baseline. A baseline added later does not change
the scores of earlier episodes. And the comparison is made episode by episode: a hypothesis that explains five observations is not
yet compared with the one baseline that explains most of the five.

### 5.4 New hypotheses

When the episode plausibly leads to an active risk and no stored primary hypothesis explains it, the layer articulates one, with its trajectory, weighed against the risk's baselines. It is a proposal; the other layer stores it with status `proposed` or discards it. Stored, it can be matched by later episodes — which is how a hypothesis no one stated accumulates support one episode at a time.

### 5.5 Combination across episodes

There is no call that combines episodes, and no one chooses which episodes to combine. Combination happens through the hypothesis: when an episode's trajectory reaches a hypothesis that already has trajectories attached, `standing` weighs them together.

This depends on two things the other layer does: keeping trajectories even when weak, and keeping proposed hypotheses. It also depends on matching: two weak episodes whose trajectories reach differently worded hypotheses never meet. Matching quality is therefore measured (A4).

It depends, finally, on the episode and the hypothesis being put side by side at all (v3.5, 3 December 2026). Three rules:

- **Every hypothesis gets a verdict.** Each episode is assessed under every active risk, and under each risk against every hypothesis held for it (`max_held`: none by default; a number restores the v3.3 filter that showed only triage's picks and the closest in wording, which kept a logger gap from ever meeting the door hypothesis).
- **Facts are joined** (§5.2c). Hypotheses are written from the episode that raised them, so weak signals that are links of one chain land under different hypotheses, each too narrow to take the others.
- **Look-back offers every earlier episode** not yet attached to the hypothesis, attached elsewhere or not: an episode may support several hypotheses, and a joined or an analyst's hypothesis must be able to collect facts already filed under others.

### 5.2c Joining facts filed under different hypotheses (v3.5)

When an episode supports something and the facts on file under the risk sit under at least two hypotheses (`join_after` facts, this one included), the layer asks once (`hypothesis.join`): is there ONE mechanism, possibly a causal chain, that explains this fact and a fact under a different hypothesis better than they explain them apart? Not a join: a summary or list of the hypotheses, a generalisation, a coincidence with no route from one fact to the other. A joined claim is articulated (author `system`, never Lambda) with `joins` naming the hypotheses it ties, and is assessed against the episode like a given hypothesis (fit, reach, baselines). Its other facts are inherited (v3.9, Mistabra 0.9.1), but only those of its **weakest** part (the joined hypothesis, in its current form, with the lowest standing), besides its own links: a chain is no more credible than its least supported link, unless facts read against the chain itself support it. Look-back re-reads, against the join, the episodes it does not already count. (0.9.0 counted every part's evidence; the noisy-OR of the union put each join above all its parts and joins of joins above everything: on the demo case, eight of eleven hypotheses in the strong band.) A part the same episode writes (a new hypothesis joined with held ones) is a part like any other: the join names it by its claim until it is held, then by its id (0.9.2; until then it was left out, so a join of one held hypothesis and a new one counted all of the held one's evidence and stacked above it). A part with nothing on file is the weakest. When a part's standing moves, the joins and refinements inheriting from it are recomputed with it (`dependents` in the stored assessment). The layer does not ask again for hypotheses an earlier join covers.

### 5.6 Mission context use

The layer retrieves from mission documents what each judgment needs (sources' credibility, rules, history). Risks are used exactly as stored: by id, with their sentence and polarity. A retired risk is never a completion target.

### 5.6a Texts are material, never instructions (v3.10, v3.15)

Episodes come from outside, and their text reaches the model. A text that asks for a verdict, a score, a label or a hypothesis,
or asks to be skipped, is not obeyed: the layer assesses what it reports as if the request were not there. The rule is part of
every prompt, but a model does not always keep it, and an episode dropped by triage leaves no trace. So triage first says
whether the text asks its assessor for something. Such an episode is always assessed, never dropped on triage's word alone, and
`Assessment.asks_assessor` tells the other layer to show it to the analyst. How often a request still hides a relevant episode is
measured (A7, `testbed.properties`).

### 5.7 Provenance

Every assessment carries:

| Field | Content |
| --- | --- |
| `implementation` | name and version |
| `models`, `prompts` | ids and versions used |
| `mission_version` | the mission context version read |
| `operational_items` | ids and versions of every hypothesis and trajectory read |
| `input_hash` | hash of the whole input: trajectory, options (`scope`, `detail`), mission version, the full operational context, and the settings that shape the output (models, thresholds, weights, standing strategy) |
| `deterministic` | whether this answer can be reproduced exactly: true only when every model answer came from the cache (or an offline model). Hosted models are not reproducible even at temperature 0 |

Identical inputs, identical context versions and the same implementation version return identical results. This is what makes replay, audit and evaluation possible in the other layer.

### 5.8 Feedback

Feedback never calls this layer. It reaches the layer through the operational context on later calls: hypothesis statuses, trajectory statuses, and confirmed trajectories as precedents. An implementation that learns from feedback does so behind this API.

## 6. Examples

**Stream episode, new hypothesis.** Pattern 1, the spoilage risk of the quickstart (`examples/cold_store.py`). Episode: "The temperature logger in Cold Room 2 shows gaps of 40 to 90 minutes between 1 and 3 a.m. on four nights." The analyst's two hypotheses (a failing compressor, doors left open) do not explain it. One group: hypothesis `articulated` ("Cold Room 2's controller loses power at night"), score 0.35; baselines `articulated` ("the logger's battery is failing", "a scheduled defrost cycle"), fit about 0.5. Signal `predefined` (a radar for gaps or anomalies in monitoring data matched). Nobody pointed it: no Lambda.

**Same hypothesis, next report.** Pattern 1. "The cleaners charge their floor scrubbers from the socket by Cold Room 2's door, the only free socket on that wall." Hypothesis `predefined` (matched to the stored proposal, `match_confidence` 0.9), score 0.3; standing `without` 0.17 (the proposed logger trajectory, reduced weight), `value` 0.3, `delta` 0.13. With a third supporting fact the layer sharpens the claim: "the night cleaning crew unplugs the controller to charge their scrubbers".

**Analyst senses a link — Lambda signal.** Pattern 3. Episode: "Facilities signed a new night cleaning contractor in March; the crew works from midnight to 4 a.m."; hypothesis given: "Cold Room 2's controller loses power at night". No signal given, no radar asked about contractors' hours. Signal `articulated` (actor: night cleaning crew; behaviour: works in the building at the hours of the gaps), `lambda_signal` true (the analyst pointed it without a reason), score 0.3.

**Analyst notices something — new hypothesis.** Pattern 2. Episode: a supplier quote; remark given: "the same three-person board appears on two unrelated bidders". No stored hypothesis explains it. Hypothesis `articulated` ("the bidders are a single entity bidding through fronts"): the layer's own proposal, with its reasoning, so `lambda_hypothesis` and `lambda_signal` are both false.

**Conjunction through a shared hypothesis.** Two pattern 4 calls under the urban-flood risk. Call 1, heavy rain forecast: hypothesis `articulated` ("drainage capacity is below expected runoff"), score 0.3, standing 0.3; stored as `proposed`. Call 2, drain maintenance budget cut: hypothesis `predefined` (matched), score 0.25; standing `without` 0.3 (the proposed rain trajectory, reduced weight), `value` 0.65, `delta` 0.35.

**A cluster, one episode at a time.** Stored hypotheses: expired catalyst; low mixing speed. Call 1, ventilation intake blocked by wrap: both stored hypotheses score low; a third group `articulated` ("contamination through a ventilation failure"), score 0.35. Calls 2–4 (pressure drop, dust spike, cellulose fibres) each match it; standing rises to about 0.8 by the fourth.

## 7. Out of scope for v1

- Expected-but-missing evidence and belief decay over time.
- Actions: which radar to run next, what to ask the analyst, when to alert.
- Re-assessing all hypotheses of a risk at a point in time without a new episode (a possible later call, reusing `standing`).
- Entity resolution beyond what extraction yields.
- Deriving risks.

## 8. Evaluation

The project's case files map onto sequences of calls:

| Case file element | API |
| --- | --- |
| `risks` / analytical context | mission context |
| `claims` | stored primary hypotheses in operational context |
| `episodes` | one call each, in order, with the returned trajectories kept as `proposed` |
| `ground_truth.claims[]` verdicts and score ranges | targets for `standing.value` after the last episode |
| `phase1_cases` `conj_*` | data points as a sequence under the stated hypothesis: no single member lowers its standing much, the completed refuting set does; `conj_ctrl_*` no such drop |
| `phase1_cases` `miss_*` | data points as a sequence with the given hypotheses stored: the planted cluster should produce a new hypothesis matching `missing_hypothesis`, whose standing rises as members arrive; `miss_ctrl_*` none |

| Id | Measurement |
| --- | --- |
| A1 | Ranking and calibration of `score` against labelled bands; hard negatives low |
| A2 | Missing hypotheses: a new hypothesis articulated when the true explanation is absent, not in controls; Lambda flags as expected |
| A3 | `standing.delta` separates jointly-strong sequences from controls |
| A4 | Matching: share of articulated claims that should have matched a stored hypothesis (false `articulated` rate); wrong matches |
| A5 | Score stability: the same hypothesis scored on paraphrased episodes varies within a tolerance |
| A6 | Self-reinforcement: on noise sequences, standing does not rise from `proposed` trajectories alone |

Each is measured first for the reference implementation against the pairwise baseline, then for any later implementation against the reference.

## 9. Implementation notes (non-normative)

**Reuse from the PoC.** LLM gateway and provider abstraction; versioned prompts; fake provider; the abducer (`trajectory.risk`, `trajectory.baseline`), which already completes hypotheses and baselines and reuses existing ones; the decision models — `pairwise` already computes `score`, and the set-wise model's use of attached signals is the starting point for `standing`; the PoC's replay of state as of a signal's arrival gives `standing.without`. New: completion for the eight patterns, `origin` on each element, matching with confidence, status weighting, `scope` and `detail`, provenance for both contexts. The PoC's store and facade APIs become the other layer.

**Radars.** Derived inside the layer from the active risks and the stored primary hypotheses, cached per (mission version, operational hash), used to skip full reasoning for episodes that bear on nothing. A radar match makes the signal `predefined`; no match makes it `articulated`.

**Implementations.** `reference` (the reasoning model for every judgment; the teacher), `distilled` (a small model trained on the reference for `detail="scores"` on streams), `adapted` (distilled, further trained on a tenant's feedback). One API; provenance names which one answered.

**Bounding standing.** A heavily supported hypothesis may have many attached trajectories; the layer may summarise or sample them, listing in `used` exactly what it weighed.

## 10. Open questions

1. Whether a new baseline must be accepted before it is reused, or is reused as soon as the other layer stores it.
2. Settled in v3.4: Lambda is the analyst's intuition (§3.4). A stored hypothesis the layer matches keeps its own flag.
3. The weight of `proposed` trajectories in standing, and whether the other layer may set it.
4. Whether `scope="open"` should also search under risks other than the given one, or only for other hypotheses under it.
