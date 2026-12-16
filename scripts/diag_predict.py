"""Run `chantless extract` in-process with oneshot.solve wrapped, so that after
the real solve we can score ablation configs with the SAME surrogate Chantless used ("predicted damage").

usage (cwd = chantless/mvp, chantless venv):
  python diag_predict.py OUT.json Q3KM_IMPORT_MASK.json -- extract --config CFG --reset search --upto search

Configs are expressed in Chantless's option space (group -> tier or (tier, width)). Uniform Q3_K_M is approximated by
the imported Q3_K_M group tiers mapped to the nearest probed tier (mapping recorded in OUT.json).
"""
import json, sys

import chantless.oneshot as O
from chantless import cli

OUT, IMP = sys.argv[1], sys.argv[2]
rest = sys.argv[sys.argv.index("--") + 1:]
LADDER = ["BF16", "Q8_0", "Q6_K", "Q5_K", "Q4_K", "Q3_K", "IQ3_S", "IQ3_XXS", "Q2_K", "IQ2_XS"]
_orig = O.solve
state = {"done": False}


def _tier(o):
    return o[0] if isinstance(o, tuple) else o


def wrapped(sur, options, cost, budget, header, **kw):
    m = _orig(sur, options, cost, budget, header, **kw)
    if state["done"]:
        return m
    state["done"] = True
    imp = json.load(open(IMP))["groups"]

    def pick(g, tier, width=None):
        c = [o for o in options[g] if _tier(o) == tier]
        if not c:
            return None
        if width is None:
            return max(c, key=lambda o: o[1] if isinstance(o, tuple) else 0)
        c = [o for o in c if isinstance(o, tuple) and o[1] == width]
        return c[0] if c else None

    base, mapping = {}, {}
    for g in options:
        want = imp.get(g, {}).get("tier", "Q3_K")
        p = pick(g, want)
        if p is None:  # nearest available tier at or below want's precision, else above
            i = LADDER.index(want) if want in LADDER else LADDER.index("Q3_K")
            order = LADDER[i:] + LADDER[:i][::-1]
            for t in order:
                p = pick(g, t)
                if p is not None:
                    break
            mapping[g] = f"{want}->{_tier(p)}"
        base[g] = p

    def score(mm):
        x = getattr(sur, "base_x", sur.src) + sum(sur.shift(g, t) for g, t in mm.items())
        return {"pred_damage": float(sur.damage(x)), "pred_bytes": int(header + sum(cost[(g, t)] for g, t in mm.items()))}

    def width_of(o):
        return o[1] if isinstance(o, tuple) else None

    cfg = {"a0_q3km_approx": dict(base)}
    a1 = dict(base); a1["token_embd"] = pick("token_embd", "Q2_K"); cfg["a1_embd_Q2_K"] = a1
    a2 = dict(base); a2["blk.2.ffn"] = pick("blk.2.ffn", "drop"); cfg["a2_drop_blk2_ffn"] = a2
    if pick("blk.4.attn", "drop") is not None:
        a3 = dict(base); a3["blk.4.attn"] = pick("blk.4.attn", "drop"); cfg["a3_drop_blk4_attn"] = a3
    a4 = dict(base)
    for g, o in m.items():
        if g.endswith(".ffn") and _tier(o) != "drop" and width_of(o) is not None and width_of(o) < width_of(pick(g, _tier(o))):
            a4[g] = pick(g, _tier(base[g]), width_of(o)) or base[g]
    cfg["a4_primary_widths"] = a4
    a5 = dict(base)
    for il in (0, 8, 9, 10, 31, 32, 34, 33):
        g = f"blk.{il}.ffn"
        if _tier(m.get(g)) in ("IQ2_XS", "Q2_K"):
            a5[g] = pick(g, _tier(m[g]))
    cfg["a5_ffn_2bit_layers"] = a5
    cfg["a6_primary_plan"] = dict(m)
    res = {"mapping_q3km_to_probed_tiers": mapping, "budget": budget, "header": header,
           "configs": {k: score(v) for k, v in cfg.items() if None not in v.values()},
           "skipped": [k for k, v in cfg.items() if None in v.values()],
           "primary_plan": {g: list(o) if isinstance(o, tuple) else o for g, o in m.items()}}
    json.dump(res, open(OUT, "w"), indent=1)
    print("DIAG_PREDICT", json.dumps(res["configs"]), "skipped", res["skipped"], flush=True)
    return m


O.solve = wrapped
sys.argv = ["chantless"] + rest
sys.exit(cli.main())
