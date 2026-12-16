"""Summarise a Chantless run dir's sanity floors at Q8_0 + proxy prompt lengths.
usage: floor_table.py LABEL RUN_DIR"""
import json, struct, sys, statistics as st, collections
from pathlib import Path
lab, run = sys.argv[1], Path(sys.argv[2])
f = json.load(open(run / "sanity" / "floors.json"))
def ratios(kind):
    out = {}
    for g, v in f.items():
        if (kind == "attn" and g.endswith(".attn")) or (kind == "ffn" and g.endswith(".ffn")) or (kind == "head" and g == "token_embd"):
            e = v["evidence"].get("Q8_0")
            if e and e["limit"] > 0:
                out[g] = e.get("task", e.get("kl_task", 0.0)) / e["limit"]
    return out
res = {"label": lab, "run": str(run)}
for kind in ("attn", "ffn", "head"):
    r = ratios(kind)
    if r:
        vals = list(r.values())
        res[kind] = {"n": len(vals), "min": min(vals), "median": st.median(vals), "max": max(vals), "n_over_limit": sum(x > 1 for x in vals),
                     "floored_at_Q8_0": sum(f[g]["min_tier"] == "Q8_0" and not f[g]["evidence"]["Q8_0"]["ok"] for g in r)}
res["min_tier_counts"] = dict(collections.Counter(v["min_tier"] for v in f.values()))
u = json.load(open(run / "sanity" / "uniform.json"))
res["uniform_Q8_0"] = u.get("Q8_0")
tb = run / "proxy" / "task.bin"
if tb.exists():
    raw = tb.read_bytes(); (n,) = struct.unpack_from("<I", raw, 4); pos = 8; L = []; T = []
    for _ in range(n):
        nt, ng = struct.unpack_from("<II", raw, pos); pos += 8 + 4 * (nt + ng); L.append(nt); T.append(ng)
    P = [a - b for a, b in zip(L, T)]
    q = lambda xs: {"n": len(xs), "min": min(xs), "median": st.median(xs), "p90": sorted(xs)[int(0.9 * (len(xs) - 1))], "max": max(xs), "mean": round(st.mean(xs), 1)}
    res["proxy_seq_tokens"] = q(L); res["proxy_target_tokens"] = q(T); res["proxy_prompt_tokens_approx"] = q(P)
pj = run / "pool.json"
if pj.exists():
    p = json.load(open(pj)); pt = p.get("per_task", {}) if isinstance(p, dict) else {}
    res["pool"] = {sp: {"screened": len(t), "reliable": sum(1 for x in t.values() if x.get("k", 0) >= x.get("n", 1))} for sp, t in pt.items()}
json.dump(res, open(run / "floor_table.json", "w"), indent=1)
print("FLOOR_TABLE", json.dumps(res)[:1500])
