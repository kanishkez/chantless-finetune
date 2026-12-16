# Chantless on a fine-tuned Qwen3-4B (text-to-SQL)

I fine-tuned Qwen3-4B with LoRA on [BIRD](https://bird-bench.github.io/) text-to-SQL, then tried to compress it with
[Chantless](https://github.com/DeusExperiments/chantless) to about 25% of BF16 and compared it to uniform quants of the
same size.

With default settings the plan is bad, mostly because the sanity floors lock all 36 attention layers at Q8_0. I think
that's a problem with how the floors are picked. With a small change to that rule and quantization only (no layer drops or
width cuts), Chantless beats uniform at the same size.

Chantless is at `510b62e`, unmodified. Scores are execution accuracy (EX): run the predicted SQL and the reference SQL,
and compare the results.

## Results

Fine-tuning, on BIRD dev (1534 questions):

| Model | EX |
|---|---|
| Qwen3-4B | 43.61 |
| + LoRA fine-tune | 55.15 |
| + 8 samples, one retry on SQL errors, voting | 58.08 |

Compression of the fine-tune, on a held-out select split (556 questions, databases not seen in training, 3 runs each,
same imatrix on both sides). BF16 scores 54.14 here.

| | Q3_K_M size (25.8% of BF16) | IQ3_M size (24.4% of BF16) |
|---|---|---|
| Uniform | 50.78 | 46.52 |
| Chantless defaults * | 20.68 (1 run) | not scored |
| Chantless defaults *, fixed floors | 49.70 | 44.24 |
| Chantless quant-only, floors off | 53.42 | 53.60 |
| **Chantless quant-only, fixed floors** | **53.84** | **53.18** |
| vs uniform (95% CI) | +3.06 [+0.54, +5.58] | +6.65 [+3.12, +10.07] |

\* with `vocab_k: null`, see below. The 20.68 run used Chantless's own imatrix, which is worth about 1 point either way.

All of these plans fail Chantless's own gate, so I built them with `chantless build` to see how they score. They're
diagnostics, not models Chantless approved. I haven't run them on BIRD dev.

## The floor problem

For each layer, Chantless quantizes only that layer, measures the KL, and checks it against a limit. It starts at Q8_0,
goes down a tier at a time and stops at the first failure. On my fine-tune, every attention layer fails at Q8_0, but
most of them pass the same test at lower tiers:

| Tier | Attention layers passing | Median KL of one layer | Sum of per-group KLs / KL of the whole model at that tier |
|---|---|---|---|
| Q8_0 | 0/36 | 7.6e-6 | 4.48 |
| Q6_K | 19/36 | 9.9e-6 | 2.08 |
| Q5_K | 24/36 | 2.1e-5 | 1.46 |
| Q4_K | 34/36 | 5.7e-5 | 1.02 |
| Q3_K | 36/36 | 2.0e-4 | 0.88 |

Since Q8_0 is checked first, all 36 get pinned there. That's about 1.0 GB of a 2.08 GB budget, so the search has to take
it from everything else: a Q2_K head, one FFN dropped, and 22 MLPs cut down (14 of them to half width). That plan scores
20.68, against 50.90 for Q3_K_M.

Why I think Q8_0 fails:

- **The limit is relative.** It's 4x the whole model's KL per byte saved at that tier. At Q8_0 the per-group KLs add up
  to 4.48x the whole-model KL, so the average group is already over the limit.
- **The numbers are tiny.** One layer at Q8_0 gives a KL of about 7.6e-6, and the BF16 model compared with itself already
  gives 3.5e-6.

So it looks more like a problem with the test at Q8_0 than attention really being that sensitive. In the floors-off plans,
34 of the 36 attention layers sit at a tier that passes its own floor test.

### The fix I tried

Ignore failures at the top: start from the first tier that passes, then walk down as usual. It only changes the floors in
the run folder ([scripts/fix_floors.py](scripts/fix_floors.py)), Chantless itself is the same.

- **Quant-only:** it works. The plans are almost the same as with the floors off (3 and 4 of 73 groups differ), and so are
  the scores.
- **With drops and width cuts allowed:** much better than before (20.68 to 49.70), but still no better than uniform. The
  search still cuts 9 or 10 MLPs and picks a Q3_K or Q2_K head. So the floors aren't the only problem, the predicted damage
  for those choices also looks too low.

The catch is that this rule leaves very little of the floors. Nearly every group ends up allowed down to IQ1_S, because
uniform IQ1_S is so broken (KL 6.6) that everything passes there. A better rule would probably need an absolute limit too.

I also ran only the floor phase on two other setups, to see if it was the task or the fine-tuning:

| Model, task | Attention layers pinned at Q8_0 | Median KL / limit | Median prompt tokens |
|---|---|---|---|
| base, the BFCL example from the Chantless repo | 12/36 | 0.66 | 335 |
| base, BIRD | 24/36 | 1.40 | 1464 |
| fine-tune, BIRD | 36/36 | 2.43 | 1476 |

Both seem to push it up. It's one run each, and the BFCL example also differs in sampling (temperature 0.7, BIRD is
greedy) and pool size, so I can't say it's the prompt length.

## Other things I ran into

- **`vocab_k: auto` doesn't work for this task.** It kept 16384 tokens based on the search split, but the held-out
  databases have other table and column names. 553 of the 556 select questions need a token it dropped. I used
  `vocab_k: null` for everything above.
- **Damage compounds.** Each choice in the bad plan costs about 5 points or less by itself and they add up to about 8, but
  together they cost 30. The predicted damage doesn't show that. Table in [RESULTS.md](RESULTS.md).

## Questions

1. Is pinning at Q8_0 intended when Q8_0 itself fails but lower tiers pass?
2. Did you see this on your own fine-tuned models, or did you use different floor settings?
3. The quant-only plans fail the gate (deltas from -0.09 to -0.14) but nearly match BF16 on EX. Which one would you trust here?

## What's here

```
configs/        Chantless configs
chantless_env/  BIRD environment for Chantless
masks/          the plans, at both sizes
results/        per-question outputs, raw floors.json files, predicted damage, training loss
train/ eval/    LoRA training and EX scoring
splits/         split builder and the exact question ids
scripts/        scripts to rerun it
```

`python scripts/check_numbers.py` recomputes the EX and floor numbers from `results/`. It needs no GPU or packages.

To rerun it (NVIDIA GPU, `uv`, and the Spider zip in `work/data/`):

```
bash scripts/setup.sh
bash scripts/finetune.sh
bash scripts/uniform.sh
FIX_FLOORS=1 bash scripts/chantless_search.sh quant-only fixed-iq3m 1962896128
bash scripts/build_from_mask.sh work/runs/fixed-iq3m/search_result.json work/gguf/fixed-iq3m.gguf
bash scripts/eval_select.sh work/gguf/fixed-iq3m.gguf fixed-iq3m
bash scripts/floor_check.sh base-bird
```

I ran this in pieces on rented GPUs and cleaned the scripts up afterwards, so the full sequence hasn't been rerun from
scratch. The configs also pin the hash of my merged GGUF; if you train your own, change `revision` and
`expected_gguf_sha256`. The weights aren't in the repo, but I can share the LoRA adapter.
