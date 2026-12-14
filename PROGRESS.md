# Project status

## Completed

- Retrained the H256 policy on the original training partition with and without training-only error mining. Selected the augmented checkpoint on 500 fresh validation puzzles.
- Evaluated 23 frozen configurations together on 1,500 new puzzles. [Backtracking solved all 1,500](RESULTS.md). The adaptive neural policy solved 1,489.
- Added a shared search engine, branch-only accuracy, real inference counts, budget comparisons, step-by-step replay and charts linked to the recorded results.
- Packaged an [eight-puzzle demo](README.md#try-the-solver), the selected checkpoint, generated benchmark data and experiment logs.

## Limits

The historical production test was reused during development. Treat the earlier perfect score as retrospective. The new benchmark covers one generator and one neural training seed. All timing is local CPU timing. The public demo can run without the production exports, while full retraining still needs those local inputs.

Future changes should be selected on development data and assessed on a newly frozen benchmark. The current final set has already served that purpose. Useful follow-ups include repeated training seeds, different generators and paired rankings on a common set of branching states.
