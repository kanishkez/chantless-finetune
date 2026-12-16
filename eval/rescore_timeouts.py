"""Re-execute every timed-out prediction once, serially (run on an idle machine), same 30 s limit; rescore and rewrite
the preds file and its summary. Original status kept in `pred_status_gen`; idempotent (a pred is re-run only once).

usage: python eval/rescore_timeouts.py TAG [TAG ...]   (results/preds/TAG.jsonl + results/summary/TAG.json; data path
       read from the summary)
"""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
import bird  # noqa: E402

for tag in sys.argv[1:]:
    pp, sp = ROOT / "results/preds" / f"{tag}.jsonl", ROOT / "results/summary" / f"{tag}.json"
    preds, summ = [json.loads(l) for l in open(pp)], json.load(open(sp))
    data = {r["id"]: r for r in map(json.loads, open(ROOT / summ["data"] if not summ["data"].startswith("/") else summ["data"]))}
    gc = ROOT / "splits/gold_cache" / (Path(summ["data"]).stem + ".pkl")
    if gc.exists():
        bird.load_gold_cache(str(gc))
    n_to, changed, flipped = 0, 0, 0
    for r in preds:
        if r["pred_status"] != "timeout" or "pred_status_gen" in r:
            continue
        n_to += 1
        x = data[r["id"]]
        g_status, g_rows = bird.gold_result(x["db_path"], x["gold_sql"])
        st, rows, err = bird.execute_full(x["db_path"], r["pred_sql"])
        ok = g_status == "ok" and st == "ok" and bird.same_result(rows, g_rows)
        r["pred_status_gen"], r["correct_gen"] = r["pred_status"], r["correct"]
        changed += st != r["pred_status"]; flipped += ok != r["correct"]
        r["pred_status"], r["pred_err"], r["correct"] = st, err, bool(ok)
    with open(pp, "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in preds)
    n = len(preds)
    by = defaultdict(list)
    for r in preds:
        by[r.get("difficulty") or "all"].append(r["correct"])
    summ.update({"EX": sum(r["correct"] for r in preds) / n,
                 "exec_error_rate": sum(r["pred_status"] != "ok" for r in preds) / n,
                 "pred_status": dict(Counter(r["pred_status"] for r in preds)),
                 "by_difficulty": {k: {"n": len(v), "EX": sum(v) / len(v)} for k, v in sorted(by.items())}})
    prev = summ.get("timeout_rescore", {"n_timeouts": 0, "status_changed": 0, "correct_flipped": 0})
    summ["timeout_rescore"] = {"n_timeouts": prev["n_timeouts"] + n_to, "status_changed": prev["status_changed"] + changed,
                               "correct_flipped": prev["correct_flipped"] + flipped,
                               "rule": "timed-out preds re-executed once, serially, idle machine, 30 s"}
    sp.write_text(json.dumps(summ, indent=1))
    print(tag, "EX", round(summ["EX"], 4), "err", round(summ["exec_error_rate"], 4), summ["timeout_rescore"])
