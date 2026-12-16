"""Precompute gold execution results for a split (long timeout, few workers) -> pickle used by bird.score().

usage: python eval/gold_cache.py splits/dev.jsonl [--workers 4]   -> splits/gold_cache/dev.pkl
"""
import argparse, json, pickle, sys, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bird  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("--workers", type=int, default=4)
a = ap.parse_args()
rows = [json.loads(l) for l in open(a.data)]
keys = sorted({(r["db_path"], r["gold_sql"]) for r in rows})
t0 = time.time()
with ThreadPoolExecutor(a.workers) as ex:
    res = list(ex.map(lambda k: bird.execute(k[0], k[1], timeout=bird.GOLD_TIMEOUT_S), keys))
out = Path(a.data).parent / "gold_cache" / (Path(a.data).stem + ".pkl"); out.parent.mkdir(exist_ok=True)
pickle.dump(dict(zip(keys, res)), open(out, "wb"))
print(out, len(keys), dict(Counter(r[0] for r in res)), f"{time.time() - t0:.0f}s")
