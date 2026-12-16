"""Classify prediction execution errors (re-executes failing predicted SQL to get SQLite's message).

Classes: missing_quote  - SQL contains a schema identifier that needs quoting (not [A-Za-z_][A-Za-z0-9_]*) unquoted
         nonexistent_column - "no such column" not explained by missing quotes
         syntax_other, no_such_table, timeout, other
usage: python eval/errors.py results/preds/TAG.jsonl splits/dev.jsonl
"""
import json, re, sqlite3, sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bird  # noqa: E402

PLAIN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@lru_cache(maxsize=None)
def needs_quote(db_path):
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    names = set()
    for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'"):
        names.add(t)
        names |= {r[1] for r in con.execute(f"PRAGMA table_info({bird._q(t)})")}
    con.close()
    return sorted((n for n in names if not PLAIN.match(n)), key=len, reverse=True)


def unquoted_hit(sql, db_path):
    low = sql.lower()
    for n in needs_quote(db_path):
        for m in re.finditer(re.escape(n.lower()), low):
            before = low[m.start() - 1] if m.start() else " "
            if before not in "`\"[":
                return n
    return None


def classify(r, db_path):
    st, _, err = bird.execute_full(db_path, r["pred_sql"])
    if st == "timeout":
        return "timeout"
    if st == "ok":
        return "ok_on_recheck"
    e = (err or "").lower()
    if ("syntax error" in e or "no such column" in e) and unquoted_hit(r["pred_sql"], db_path):
        return "missing_quote"
    if "no such column" in e:
        return "nonexistent_column"
    if "syntax error" in e or "unrecognized token" in e:
        return "syntax_other"
    if "no such table" in e:
        return "no_such_table"
    return "other"


preds = [json.loads(l) for l in open(sys.argv[1])]
dbp = {r["id"]: r["db_path"] for r in map(json.loads, open(sys.argv[2]))}
bad = [r for r in preds if r["pred_status"] != "ok"]
c = Counter(classify(r, dbp[r["id"]]) for r in bad)
n = len(preds)
print(json.dumps({"n": n, "exec_error_rate": len(bad) / n, "n_errors": len(bad), "classes": dict(c),
                  "share_of_errors": {k: round(v / max(1, len(bad)), 3) for k, v in c.items()},
                  "missing_quote_or_nonexistent_col_share": round((c["missing_quote"] + c["nonexistent_column"]) / max(1, len(bad)), 3)}))
