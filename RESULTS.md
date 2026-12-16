# Full results

EX is execution accuracy in %. "SQL errors" is the share of predictions that fail to run. All decoding is greedy except
for the 8-sample pipeline.

## Setup

- **Fine-tune:** LoRA r=32, alpha=64, lr 1e-4, 2 epochs (918 steps), batch size 32. 14,675 examples: 7,758 from BIRD train
  and 6,917 from Spider train. Loss is on the SQL only.
- **Splits:** 12 BIRD train databases are held out of training, 6 for search (518 questions) and 6 for select (556). BIRD
  dev is only used for the fine-tuning results.
- **Uniform quants:** `llama-quantize` with an imatrix from 600 training examples.
- **Timeouts:** 30 s per query. In every greedy run, queries that time out are run again once, one at a time.

## Uniform quants of the fine-tune (select, 1 run)

| Model | Bytes | % of BF16 | EX | SQL errors |
|---|---|---|---|---|
| BF16 | 8,051,285,024 | 100 | 54.14 | 7.37 |
| Q4_K_M | 2,497,280,768 | 31.0 | 53.78 | 8.09 |
| Q4_K_S | 2,383,309,568 | 29.6 | 54.50 | 7.73 |
| Q3_K_M | 2,075,618,048 | 25.8 | 50.90 | 8.63 |
| IQ3_M | 1,962,896,128 | 24.4 | 46.58 | 13.67 |
| IQ3_XXS | 1,670,188,288 | 20.7 | 40.65 | 18.35 |
| Q2_K | 1,669,499,648 | 20.7 | 33.45 | 27.16 |
| IQ2_M | 1,512,983,808 | 18.8 | 30.76 | 32.91 |

Two builds with identical tensors scored 50.90 and 50.18, so I treat single-run gaps under about 1.5 points as noise.

## Chantless gate results

| Plan | Budget | Gate delta (95% interval) |
|---|---|---|
| floors on, `vocab_k: auto` | Q3_K_M size | -0.844 [-0.900, -0.789] |
| floors on, `vocab_k: auto` | IQ3_M size | -0.834 [-0.872, -0.797] |
| floors on, no vocab trim | Q3_K_M size | -0.666 [-0.876, -0.456] |
| floors on, no vocab trim | IQ3_M size | -0.560 [-0.727, -0.392] |
| floors off, quant only | Q3_K_M size | -0.086 [-0.141, -0.031] |
| floors off, quant only | IQ3_M size | -0.126 [-0.184, -0.068] |
| fixed floors, quant only | Q3_K_M size | -0.109 [-0.177, -0.042] |
| fixed floors, quant only | IQ3_M size | -0.139 [-0.200, -0.078] |
| fixed floors, drops and widths on | Q3_K_M size | -0.156 [-0.242, -0.069] |
| fixed floors, drops and widths on | IQ3_M size | -0.301 [-0.448, -0.155] |

All of them fail, so `freeze` refused every one.

## What breaks the floors-on plan (select, 1 run each)

Each row is uniform Q3_K_M plus one choice from the floors-on plan at Q3_K_M size.

| Change | Bytes | EX | vs Q3_K_M | Predicted damage |
|---|---|---|---|---|
| none (Q3_K_M rebuilt through Chantless) | 2,075,618,016 | 50.18 | -0.72 | 0.0086 |
| head to Q2_K | 1,884,178,688 | 48.02 | -2.88 | 0.0094 |
| drop `blk.2.ffn` | 2,040,197,632 | 51.08 | +0.18 | 0.0108 |
| drop `blk.4.attn` * | 2,062,601,568 | 50.90 | 0.00 | 0.0112 |
| MLP width cuts (22 layers) | 1,770,394,496 | 45.68 | -5.22 | 0.0183 |
| 2-bit FFNs (8 layers) | 1,970,944,768 | 50.54 | -0.36 | 0.0118 |
| **the whole plan** | 2,075,461,792 | **20.68** | **-30.22** | 0.0237 |

\* This one is from the IQ3_M-size plan.

- The whole plan was built with Chantless's own imatrix, the other rows with the same one as the uniform quants.
- 260 of the whole plan's 324 SQL errors are syntax errors. Q3_K_M has 1.
- The predicted damage for the single changes is on an approximate base. With the floors on, attention only has Q8_0 as an
  option, so "Q3_K_M" comes out at 2.82 GB there. Compare those rows with each other, not with the last one.

## Floors off vs uniform (select, 3 runs each)

| Size | Imatrix for the Chantless build | Chantless runs | Uniform runs | Difference (95% CI) |
|---|---|---|---|---|
| Q3_K_M | same as uniform | 52.70, 54.14, 53.42 | 50.90, 50.36, 51.08 | +2.64 [+0.12, +5.16] |
| IQ3_M | same as uniform | 53.96, 53.60, 53.24 | 46.40, 46.76, 46.40 | +7.07 [+3.60, +10.49] |
| Q3_K_M | Chantless's own | 53.06, 52.88, 52.70 | 50.90, 50.36, 51.08 | +2.10 [-0.48, +4.62] |
| IQ3_M | Chantless's own | 54.50, 54.32, 54.50 | 46.40, 46.76, 46.40 | +7.91 [+4.32, +11.33] |

The other way around, uniform quants with Chantless's imatrix score 51.62 (Q3_K_M) and 47.48 (IQ3_M) in one run each, so
the imatrix explains about 1 point.

| Tiers picked | Attention | FFN | Head |
|---|---|---|---|
| Q3_K_M size | Q4_K x29, Q3_K x6, Q2_K x1 | Q4_K x13, Q3_K x19, IQ2_XS x3, Q2_K x1 | Q6_K |
| IQ3_M size | Q4_K x25, Q3_K x7, Q2_K x3, IQ2_XS x1 | Q4_K x5, Q3_K x26, IQ2_XS x4, Q2_K x1 | Q6_K |

Two things to keep in mind:

- Select is also the split Chantless's gate uses, and I looked at several setups on it. A clean number would need a run on
  BIRD dev.
- The smaller plan scores about the same as the bigger one. I don't know why.

## Fixed floors (select, 3 runs each)

Same imatrix as uniform. "Defaults" means drops and width cuts are allowed, with `vocab_k: null`.

| Mode | Size | Runs | Mean | vs uniform (95% CI) | vs floors off, quant-only (95% CI) |
|---|---|---|---|---|---|
| quant-only | Q3_K_M | 53.60, 53.60, 54.32 | 53.84 | +3.06 [+0.54, +5.58] | +0.42 [-0.84, +1.68] |
| quant-only | IQ3_M | 53.06, 53.24, 53.24 | 53.18 | +6.65 [+3.12, +10.07] | -0.42 [-2.22, +1.32] |
| defaults | Q3_K_M | 50.00, 49.28, 49.82 | 49.70 | -1.08 [-3.90, +1.74] | -3.72 [-6.06, -1.38] |
| defaults | IQ3_M | 44.42, 44.60, 43.71 | 44.24 | -2.28 [-5.94, +1.26] | -9.35 [-12.65, -6.06] |

| Plan | Attention | FFN | Head | MLPs cut (to half) | Drops |
|---|---|---|---|---|---|
| quant-only, Q3_K_M size | Q6_K x1, Q4_K x28, Q3_K x7 | Q4_K x12, Q3_K x20, Q2_K x1, IQ2_XS x3 | Q6_K | 0 | 0 |
| quant-only, IQ3_M size | Q6_K x1, Q4_K x24, Q3_K x8, Q2_K x3 | Q4_K x4, Q3_K x27, Q2_K x1, IQ2_XS x4 | Q6_K | 0 | 0 |
| defaults, Q3_K_M size | Q6_K x6, Q4_K x25, Q3_K x5 | Q4_K x31, Q3_K x3, Q2_K x1, IQ2_XS x1 | Q3_K | 9 (2) | 0 |
| defaults, IQ3_M size | Q6_K x3, Q4_K x26, Q3_K x7 | Q4_K x28, Q3_K x6, Q2_K x1, IQ2_XS x1 | Q2_K | 10 (4) | 0 |

The quant-only runs also keep the head at Q6_K or better, so I can't say how much of the gap between the two modes comes
from the width cuts and how much from the head.

These ran on a different machine than the uniform runs. Uniform Q3_K_M rerun there scored 50.72, in line with the others.

## Floor phase at Q8_0

KL / limit, where above 1 means the group fails and gets pinned at Q8_0.

| Model, task | Attention pinned | min / median / max | FFN pinned | min / median / max |
|---|---|---|---|---|
| base, BFCL example | 12/36 | 0.05 / 0.66 / 2.88 | 2/36 | 0.02 / 0.22 / 1.46 |
| base, BIRD | 24/36 | 0.09 / 1.40 / 2.63 | 1/36 | 0.05 / 0.42 / 2.08 |
| fine-tune, BIRD | 36/36 | 1.45 / 2.43 / 2.98 | 7/36 | 0.56 / 0.84 / 1.97 |

The raw `floors.json` is in `results/floors/` for both BIRD runs. For BFCL I only kept the summary. The base-on-BIRD probes
were collected over a few restarts on different machines, and I didn't check that the reference outputs matched between them.

## `vocab_k: auto`

Auto picked K=16384 with a fidelity of 1.0, measured on the same split the token counts came from. Reference queries that
need at least one dropped token:

| Split | Queries |
|---|---|
| search (where the counts come from) | 85/518 |
| select | 553/556 |
| BIRD dev | 1496/1534 |

Examples of dropped tokens: `_reviews`, `County`, `CAST`.

## Sampling pipeline (BIRD dev)

8 samples at temperature 0.7 plus the greedy answer. Queries that fail get one retry with the SQLite error, then the most
common result wins.

| | EX |
|---|---|
| greedy fine-tune | 55.15 |
| pipeline | 58.08, +2.93 [+1.96, +3.98] |
| at least one of the 9 candidates is right | 68.19 |

I picked 8 samples on the select split and ran the pipeline once on dev.
