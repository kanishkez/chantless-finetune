`ids/` has the exact question ids for each split. `make_splits.py --from-ids` rebuilds the jsonl files from the original
BIRD and Spider downloads. The questions themselves aren't included here.

`search` and `select` are databases held out of training. `exam_placeholder` is 40 Spider dev questions, only there because
Chantless requires a non-empty exam split. It's never scored.
