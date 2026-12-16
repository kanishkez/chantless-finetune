"""Placeholder 'exam' split, only because chantless.env.protocol.validate_environment requires a non-empty exam split.
Chantless never runs it here (every extract stops at --upto search/freeze; the real exam is BIRD dev, run outside
Chantless). Source: Spider *dev* (DBs disjoint from Spider train by construction), minus any DB name in BIRD dev or in
train/search/select. 40 questions, round-robin over DBs, deterministic. Gold not pre-validated (never scored)."""
import json, sys
from collections import defaultdict
from pathlib import Path
S = Path(__file__).resolve().parent
D = S.parent / "work/data"
used = {json.loads(l)["db_id"] for f in ("train", "search", "select", "dev") for l in open(S / f"{f}.jsonl")}
rows = json.load(open(D / "spider_data/dev.json"))
by = defaultdict(list)
for i, r in enumerate(rows):
    if r["db_id"] not in used:
        by[r["db_id"]].append({"id": f"spiderdev:{i}", "source": "spider_dev", "db_id": r["db_id"],
                               "db_path": str(D / "spider_data/database" / r["db_id"] / f"{r['db_id']}.sqlite"),
                               "question": r["question"], "evidence": "", "gold_sql": r["query"],
                               "difficulty": None, "split": "exam"})
out, dbs = [], sorted(by)
while len(out) < 40 and any(by[d] for d in dbs):
    for d in dbs:
        if by[d] and len(out) < 40:
            out.append(by[d].pop(0))
with open(S / "exam_placeholder.jsonl", "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in out)
print("exam placeholder", len(out), "from", len({r["db_id"] for r in out}), "DBs; excluded used DB names:", len(used))
