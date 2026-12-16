"""Build all data splits. Deterministic (seeded); writes splits/*.jsonl + splits/manifest.json with DB lists, counts and
sha256 of every file.

- dev.jsonl      BIRD dev, all 1,534 questions, untouched. Final eval only.
- search.jsonl / select.jsonl
                 Whole databases held out of BIRD train (never seen by the LoRA), split *by database* into Chantless's
                 search split (mask search) and select split (Chantless's internal gate). Questions whose gold SQL fails,
                 times out or returns an empty result are dropped here (an empty gold result makes the verifier vacuous).
- train.jsonl    BIRD train minus held-out DBs + Spider train_spider, minus any Spider DB whose name appears in BIRD dev
                 or among the held-out BIRD DBs. Examples whose gold SQL fails or times out are dropped.

The gold check has a 30 s limit, so which slow queries get dropped depends on the machine. splits/ids/*.txt are the exact
question ids I used; --from-ids rebuilds those splits and skips the gold check.

usage: python splits/make_splits.py --from-ids [--data work/data] [--out splits]
"""
import argparse, hashlib, json, random, sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
import bird  # noqa: E402

SEED = 20261210
HOLDOUT_MIN_Q = 1200      # held-out BIRD-train questions (before gold filtering), across >= HOLDOUT_MIN_DBS databases
HOLDOUT_MIN_DBS = 10
HOLDOUT_MAX_Q_PER_DB = 250  # skip very large DBs so the held-out set covers many schemas


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def gold_check(rows, workers=16):
    def f(r):
        st, res = bird.execute(r["db_path"], r["gold_sql"])
        return st, (len(res) if res is not None else None)
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(f, rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "work/data")); ap.add_argument("--out", default=str(ROOT / "splits"))
    ap.add_argument("--from-ids", action="store_true", help="use the question ids in splits/ids/ instead of the gold check")
    a = ap.parse_args()
    D, out = Path(a.data).resolve(), Path(a.out); out.mkdir(exist_ok=True)

    dev_dir = D / "dev_20240627"
    dev = [{"id": f"dev:{r['question_id']}", "source": "bird_dev", "db_id": r["db_id"],
            "db_path": str(dev_dir / "dev_databases" / r["db_id"] / f"{r['db_id']}.sqlite"),
            "question": r["question"], "evidence": r.get("evidence", ""), "gold_sql": r["SQL"],
            "difficulty": r.get("difficulty")} for r in json.load(open(dev_dir / "dev.json"))]
    dev_dbs = sorted({r["db_id"] for r in dev})

    tr_dir = D / "train"
    btrain = [{"id": f"btrain:{i}", "source": "bird_train", "db_id": r["db_id"],
               "db_path": str(tr_dir / "train_databases" / r["db_id"] / f"{r['db_id']}.sqlite"),
               "question": r["question"], "evidence": r.get("evidence", ""), "gold_sql": r["SQL"], "difficulty": None}
              for i, r in enumerate(json.load(open(tr_dir / "train.json")))]
    if a.from_ids:
        sp = [{"id": f"spider:{i}", "source": "spider_train", "db_id": r["db_id"],
               "db_path": str(D / "spider_data" / "database" / r["db_id"] / f"{r['db_id']}.sqlite"),
               "question": r["question"], "evidence": "", "gold_sql": r["query"], "difficulty": None}
              for i, r in enumerate(json.load(open(D / "spider_data" / "train_spider.json")))]
        by_id = {r["id"]: r for r in dev + btrain + sp}
        for split in ("search", "select", "train", "dev"):
            rows = [dict(by_id[i]) for i in (ROOT / "splits/ids" / f"{split}.txt").read_text().split()]
            if split in ("search", "select"):
                for r in rows:
                    r["split"] = split
            (out / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            print(split, len(rows))
        return
    per_db = Counter(r["db_id"] for r in btrain)
    assert not (set(per_db) & set(dev_dbs)), "BIRD train/dev DB overlap"

    rnd = random.Random(SEED)
    cands = sorted(db for db, n in per_db.items() if n <= HOLDOUT_MAX_Q_PER_DB)
    rnd.shuffle(cands)
    held, n_held = [], 0
    for db in cands:
        if n_held >= HOLDOUT_MIN_Q and len(held) >= HOLDOUT_MIN_DBS:
            break
        held.append(db); n_held += per_db[db]
    # search/select by database, greedy-balanced on question count
    held_sorted = sorted(held, key=lambda d: -per_db[d])
    groups = {"search": [], "select": []}
    for db in held_sorted:
        g = min(groups, key=lambda k: (sum(per_db[d] for d in groups[k]), k))
        groups[g].append(db)

    spider_dir = D / "spider_data"
    excl = set(dev_dbs) | set(held)
    sp_all = json.load(open(spider_dir / "train_spider.json"))
    spider = [{"id": f"spider:{i}", "source": "spider_train", "db_id": r["db_id"],
               "db_path": str(spider_dir / "database" / r["db_id"] / f"{r['db_id']}.sqlite"),
               "question": r["question"], "evidence": "", "gold_sql": r["query"], "difficulty": None}
              for i, r in enumerate(sp_all)]
    sp_dropped_dbs = sorted({r["db_id"] for r in spider if r["db_id"] in excl})
    spider = [r for r in spider if r["db_id"] not in excl]

    manifest = {"seed": SEED, "holdout_rule": {"min_q": HOLDOUT_MIN_Q, "min_dbs": HOLDOUT_MIN_DBS,
                                                "max_q_per_db": HOLDOUT_MAX_Q_PER_DB},
                "bird_dev_dbs": dev_dbs, "heldout_dbs": {k: sorted(v) for k, v in groups.items()},
                "spider_dbs_dropped_name_overlap": sp_dropped_dbs, "counts": {}, "dropped": {}, "sha256": {}}

    # Chantless splits: gold must execute ok with a non-empty result
    for split, dbs in groups.items():
        rows = [r for r in btrain if r["db_id"] in set(dbs)]
        chk = gold_check(rows)
        keep = [r for r, (st, n) in zip(rows, chk) if st == "ok" and n]
        manifest["dropped"][split] = dict(Counter(st if st != "ok" else "empty" for st, n in chk if not (st == "ok" and n)))
        for r in keep:
            r["split"] = split
        (out / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in keep))
        manifest["counts"][split] = {"questions": len(keep), "dbs": len(dbs)}

    held_set = set(held)
    train = [r for r in btrain if r["db_id"] not in held_set] + spider
    chk = gold_check(train)
    manifest["dropped"]["train"] = dict(Counter((r["source"], st) for r, (st, n) in zip(train, chk) if st != "ok"))
    manifest["dropped"]["train"] = {f"{k[0]}:{k[1]}": v for k, v in manifest["dropped"]["train"].items()}
    train = [r for r, (st, n) in zip(train, chk) if st == "ok"]
    (out / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in train))
    manifest["counts"]["train"] = dict(Counter(r["source"] for r in train))
    manifest["counts"]["train_dbs"] = len({(r["source"], r["db_id"]) for r in train})

    (out / "dev.jsonl").write_text("".join(json.dumps(r) + "\n" for r in dev))
    manifest["counts"]["dev"] = {"questions": len(dev), "dbs": len(dev_dbs),
                                 "by_difficulty": dict(Counter(r["difficulty"] for r in dev))}
    # leakage asserts
    tr_dbs = {r["db_id"] for r in train}
    assert not (tr_dbs & set(dev_dbs)), "train touches a BIRD dev DB name"
    assert not (tr_dbs & held_set), "train touches a held-out DB name"
    assert not (set(groups["search"]) & set(groups["select"]))
    for f in ("dev", "search", "select", "train"):
        manifest["sha256"][f"{f}.jsonl"] = sha(out / f"{f}.jsonl")
    for src in (dev_dir / "dev.json", tr_dir / "train.json", spider_dir / "train_spider.json"):
        manifest["sha256"][str(src.relative_to(D))] = sha(src)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({k: manifest[k] for k in ("counts", "dropped", "heldout_dbs", "spider_dbs_dropped_name_overlap")}, indent=1))


if __name__ == "__main__":
    main()
