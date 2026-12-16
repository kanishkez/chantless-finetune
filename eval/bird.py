"""Shared BIRD/Spider text-to-SQL logic: schema rendering, prompt, SQL extraction, timed execution, EX scoring.

Used identically by the eval runner, the SFT data builder and the Chantless environment, so the prompt the model is
trained on, searched on and evaluated on is byte-identical.
"""
from __future__ import annotations

import re
import sqlite3
import threading
import time
from functools import lru_cache

N_SAMPLES = 3          # sample values per column
SAMPLE_CHARS = 40      # truncate long sample values
EXEC_TIMEOUT_S = 30.0

INSTRUCTION = ("Write a single SQLite query that answers the question. "
               "Return only the query in a ```sql code block.")


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _connect(db_path: str) -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
    con.text_factory = lambda b: b.decode("utf-8", errors="replace")
    return con


def _fmt_val(v) -> str:
    s = repr(v) if not isinstance(v, str) else v
    s = s.replace("\n", " ")
    return s[:SAMPLE_CHARS] + ("…" if len(s) > SAMPLE_CHARS else "")


@lru_cache(maxsize=512)
def schema_text(db_path: str) -> str:
    """CREATE TABLE statements (as stored in sqlite_master) + up to N_SAMPLES distinct non-null values per column."""
    con = _connect(db_path)
    out = []
    tables = con.execute("SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' "
                         "ORDER BY name").fetchall()
    for name, sql in tables:
        out.append(re.sub(r"[ \t]+", " ", (sql or "").strip()) + ";")
        lines = []
        for col in [r[1] for r in con.execute(f"PRAGMA table_info({_q(name)})")]:
            try:
                rows = con.execute(f"SELECT {_q(col)} FROM {_q(name)} WHERE {_q(col)} IS NOT NULL LIMIT 200").fetchall()
            except sqlite3.Error:
                rows = []
            seen = []
            for (v,) in rows:
                if v not in seen:
                    seen.append(v)
                if len(seen) == N_SAMPLES:
                    break
            if seen:
                lines.append(f"--   {col}: " + ", ".join(_fmt_val(v) for v in seen))
        if lines:
            out.append(f"-- Sample values for {name}:\n" + "\n".join(lines))
    con.close()
    return "\n".join(out)


def user_message(db_path: str, question: str, evidence: str | None) -> str:
    parts = ["Database schema (SQLite):", schema_text(db_path), ""]
    if evidence and evidence.strip():
        parts += [f"External knowledge: {evidence.strip()}", ""]
    parts += [f"Question: {question.strip()}", "", INSTRUCTION]
    return "\n".join(parts)


def messages(db_path: str, question: str, evidence: str | None) -> list[dict]:
    return [{"role": "user", "content": user_message(db_path, question, evidence)}]


def target_text(sql: str) -> str:
    """SFT target: the gold SQL in a ```sql block, no reasoning."""
    return f"```sql\n{sql.strip()}\n```"


def render(tok, msgs: list[dict], completion: str | None = None) -> str:
    """Qwen3 chat template, non-thinking (the template inserts an empty <think></think> block)."""
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return p if completion is None else p + completion + tok.eos_token


_SQL_BLOCK = re.compile(r"```sql\s*(.*?)```", re.S | re.I)
_SELECT = re.compile(r"((?:WITH|SELECT)\b.*?)(?:;|$)", re.S | re.I)


def extract_sql(text: str) -> tuple[str, str]:
    """-> (sql, how) with how in {"block", "fallback", "none"}. Thinking blocks are stripped first."""
    text = re.sub(r"<think>.*?(?:</think>|$)", "", text or "", flags=re.S)
    blocks = _SQL_BLOCK.findall(text)
    if blocks:
        return blocks[-1].strip().rstrip(";").strip(), "block"
    m = _SELECT.search(text.replace("```", " "))
    if m:
        return m.group(1).strip(), "fallback"
    return "", "none"


def execute_full(db_path: str, sql: str, timeout: float = EXEC_TIMEOUT_S):
    """-> (status, rows, err) with status in {"ok", "error", "timeout"}. Read-only; interrupted at `timeout` seconds."""
    if not sql.strip():
        return "error", None, "empty sql"
    con = _connect(db_path)
    deadline = time.monotonic() + timeout
    con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
    try:
        rows = con.execute(sql).fetchall()
        return "ok", rows, None
    except sqlite3.OperationalError as e:
        return ("timeout" if "interrupted" in str(e) else "error"), None, str(e)[:300]
    except Exception as e:
        return "error", None, f"{type(e).__name__}: {e}"[:300]
    finally:
        con.close()


def execute(db_path: str, sql: str, timeout: float = EXEC_TIMEOUT_S):
    """-> (status, rows)."""
    st, rows, _ = execute_full(db_path, sql, timeout)
    return st, rows


def same_result(a, b) -> bool:
    """Official BIRD EX comparison: equal as sets of rows."""
    return set(map(tuple, a)) == set(map(tuple, b))


GOLD_TIMEOUT_S = 600.0   # gold results are precomputed once (eval/gold_cache.py) with a long timeout, so a slow gold
                         # query under parallel load is never charged to the model; predictions keep EXEC_TIMEOUT_S.
_gold_lock = threading.Lock()
_gold_cache: dict[tuple[str, str], tuple] = {}


def load_gold_cache(path: str) -> int:
    import pickle
    d = pickle.load(open(path, "rb"))
    with _gold_lock:
        _gold_cache.update(d)
    return len(d)


def gold_result(db_path: str, gold_sql: str):
    key = (db_path, gold_sql)
    with _gold_lock:
        if key in _gold_cache:
            return _gold_cache[key]
    r = execute(db_path, gold_sql, timeout=GOLD_TIMEOUT_S)
    with _gold_lock:
        _gold_cache[key] = r
    return r


def score(db_path: str, gold_sql: str, pred_text: str) -> dict:
    sql, how = extract_sql(pred_text)
    g_status, g_rows = gold_result(db_path, gold_sql)
    p_status, p_rows, p_err = execute_full(db_path, sql)
    ok = g_status == "ok" and p_status == "ok" and same_result(p_rows, g_rows)
    return {"pred_sql": sql, "extract": how, "pred_status": p_status, "pred_err": p_err, "gold_status": g_status,
            "correct": bool(ok)}
