# Test data — fictional "Community Safety Trust"

- `context/` — three documents the customer would upload: who they are, past cases, sources and credibility.
- `risks.json` — two risks; `attack` is the labelled one, `burglary` is unrelated.
- `episodes.jsonl` — 31 episodes: 16 signals across the strength range (ep16: no radar asks for it), 8 hard negatives that mirror
  a positive's surface with an ordinary explanation, 4 easy negatives, 3 missing-information cases.
- `labels.json` — human-labelled bands per episode for the `attack` risk, ordering constraints (counterfactual pairs),
  and the expected accumulation order on Elm Street.

All names, places and organisations are fictional.
