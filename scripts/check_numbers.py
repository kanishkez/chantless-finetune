"""Recompute the numbers in README.md and RESULTS.md from the files in results/. Standard library only.

usage: python scripts/check_numbers.py
"""
import json
import random
import statistics as st
from pathlib import Path

R = Path(__file__).resolve().parent.parent / "results"
TIERS = ["Q8_0", "Q6_K", "Q5_K", "Q4_K", "Q3_K", "Q2_K", "IQ2_XS", "IQ1_S"]


def load(name):
    return {r["id"]: r for r in map(json.loads, open(R / "preds" / f"{name}.jsonl"))}


def ex(p):
    return 100 * sum(r["correct"] for r in p.values()) / len(p)


def errors(p):
    return 100 * sum(r["pred_status"] != "ok" for r in p.values()) / len(p)


def paired_ci(a, b, n_boot=10_000, seed=20261213):
    """a, b: lists of runs. Average each question over its runs, then bootstrap over questions."""
    ids = sorted(a[0])
    d = [st.fmean(r[i]["correct"] for r in a) - st.fmean(r[i]["correct"] for r in b) for i in ids]
    rng = random.Random(seed)
    boots = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(n_boot))
    return 100 * st.fmean(d), 100 * boots[int(0.025 * n_boot)], 100 * boots[int(0.975 * n_boot) - 1]


print("BIRD dev")
dev = {k: load(f"dev/{k}") for k in ("base", "finetune", "finetune-pipeline")}
for k, p in dev.items():
    print(f"  {k:20s} {ex(p):.2f}  (n={len(p)})")
pipe, ft = dev["finetune-pipeline"], dev["finetune"]
print("  pipeline vs fine-tune: {:+.2f} [{:+.2f}, {:+.2f}]".format(*paired_ci([pipe], [ft])),
      f"won {sum(pipe[i]['correct'] and not ft[i]['correct'] for i in ft)}",
      f"lost {sum(ft[i]['correct'] and not pipe[i]['correct'] for i in ft)}",
      f"any of 9 candidates correct {100 * sum(r['any_correct'] for r in pipe.values()) / len(pipe):.2f}")

print("\nselect split, 1 run each: EX, SQL error rate")
for f in sorted((R / "preds/select").glob("*.jsonl")):
    if f.stem[-3:-1] != "-r":
        p = load(f"select/{f.stem}")
        print(f"  {f.stem:32s} {ex(p):.2f}  {errors(p):.2f}")

print("\nfloors off vs uniform at the same size, 3 runs each")
for im in ("", "-proxy-imatrix"):
    for q in ("Q3_K_M", "IQ3_M"):
        a = [load(f"select/floors-off-{q}-size{im}-r{k}") for k in (1, 2, 3)]
        b = [load(f"select/uniform-{q}-r{k}") for k in (1, 2, 3)]
        print(f"  {q + im:22s} {st.fmean(map(ex, a)):.2f} vs {st.fmean(map(ex, b)):.2f}",
              "diff {:+.2f} [{:+.2f}, {:+.2f}]".format(*paired_ci(a, b)),
              " runs", [round(ex(p), 2) for p in a], [round(ex(p), 2) for p in b])

print("\nfixed floors (scripts/fix_floors.py), 3 runs each")
for q in ("Q3_K_M", "IQ3_M"):
    runs = lambda n: [load(f"select/{n}-r{k}") for k in (1, 2, 3)]
    uni, off = runs(f"uniform-{q}"), runs(f"floors-off-{q}-size")
    for mode in ("quant", "default"):
        a = runs(f"fixed-floors-{mode}-{q}-size")
        print(f"  {q:7s} {mode:8s} {st.fmean(map(ex, a)):.2f}", [round(ex(p), 2) for p in a],
              "vs uniform {:+.2f} [{:+.2f}, {:+.2f}]".format(*paired_ci(a, uni)),
              " vs floors off {:+.2f} [{:+.2f}, {:+.2f}]".format(*paired_ci(a, off)))

print("\nfloor test at Q8_0: KL / limit, above 1 = fails")
for name in ("base-bird", "finetune-bird"):
    f = json.load(open(R / f"floors/{name}.floors.json"))
    u = json.load(open(R / f"floors/{name}.uniform.json"))
    q8 = {g: v["evidence"]["Q8_0"] for g, v in f.items()}
    for kind in (".attn", ".ffn"):
        x = [e["task"] / e["limit"] for g, e in q8.items() if g.endswith(kind)]
        print(f"  {name:14s} {kind[1:]:4s} fail {sum(v > 1 for v in x)}/{len(x)}  min/median/max "
              f"{min(x):.2f}/{st.median(x):.2f}/{max(x):.2f}")
    print(f"  {name:14s} sum of per-group KL / whole-model KL = "
          f"{sum(e['task'] for e in q8.values()) / u['Q8_0']['task']:.2f}  (whole model {u['Q8_0']['task']:.2e})")
s = json.load(open(R / "floors/base-bfcl.summary.json"))
for kind in ("attn", "ffn"):
    x = s[kind]
    print(f"  base-bfcl      {kind:4s} fail {x['floored_at_Q8_0']}/{x['n']}  min/median/max "
          f"{x['min']:.2f}/{x['median']:.2f}/{x['max']:.2f}")

print("\nfine-tune on BIRD, floor test at every tier: groups passing, median KL, sum of solo KL / whole-model KL")
f = json.load(open(R / "floors/finetune-bird.floors.json"))
u = json.load(open(R / "floors/finetune-bird.uniform.json"))
for t in TIERS:
    row = f"  {t:7s}"
    for kind in (".attn", ".ffn"):
        e = [v["evidence"][t] for g, v in f.items() if g.endswith(kind)]
        row += f" {kind[1:]} {sum(x['ok'] for x in e):2d}/{len(e)} {st.median(x['task'] for x in e):.1e} "
    tot = sum(v["evidence"][t]["task"] for v in f.values() if t in v["evidence"])
    print(row, f"{tot / u[t]['task']:.2f}")
for q in ("Q3_K_M", "IQ3_M"):
    g = json.load(open(R.parent / f"masks/floors-off-{q}-size.json"))["groups"]
    ok = [f[n]["evidence"][v["tier"]]["ok"] for n, v in g.items() if n.endswith(".attn")]
    print(f"  attention tiers picked by floors-off-{q}-size that pass their own floor test: {sum(ok)}/{len(ok)}")
