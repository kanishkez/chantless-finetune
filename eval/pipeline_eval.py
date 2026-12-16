"""Fine-tuned model + inference pipeline: greedy + K samples, execution-guided retry, execution-result voting.

Reported as a SEPARATE row ("fine-tuned + inference pipeline"); the greedy single-shot protocol and its numbers are
unchanged. One run stores every candidate, so all variants come from the same generations:
  greedy | greedy+retry | vote@k (k = 1..K samples + greedy) with and without retry | oracle@k (any candidate correct)

Candidates
  c0      greedy (temp 0, top_k 1, seed 0) -- identical to the single-shot eval
  c1..cK  samples (temperature T, top_p P, top_k 20, seed = k), Qwen3 non-thinking sampling defaults
Retry     any candidate whose SQL errors/times out gets ONE greedy repair turn: the model sees its own answer and the
          SQLite error and returns a corrected ```sql block. (No gold information is ever shown.)
Vote      among candidates that execute OK, group by result set (BIRD set-of-rows equality); pick the largest group;
          ties -> the group containing c0, else the group whose first member has the lowest index. If nothing executes,
          fall back to c0 (after retry). Gold is used ONLY to score the final choice and for the oracle column.

usage: python eval/pipeline_eval.py --model ft-bf16.gguf --hf-dir MERGED --data splits/select.jsonl --tag NAME
           [--k 8] [--temperature 0.7] [--top-p 0.8] [--limit N]
Writes results/preds/<tag>.jsonl (all candidates) and results/summary/<tag>.json (variant table).
"""
from __future__ import annotations

import argparse, hashlib, json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
import bird  # noqa: E402
from run_eval import LLAMA_BIN, start_server  # noqa: E402

REPAIR = ("Executing that query on the database failed with this SQLite error:\n{err}\n\n"
          "Fix the query. Return only the corrected SQLite query in a ```sql block.")


def gen(url, prompt, max_tokens, temperature, top_p, top_k, seed):
    body = json.dumps({"prompt": prompt, "n_predict": max_tokens, "temperature": temperature, "top_p": top_p,
                       "top_k": top_k, "seed": seed, "cache_prompt": False}).encode()
    err = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url + "/completion", body, {"Content-Type": "application/json"})
            r = json.load(urllib.request.urlopen(req, timeout=900))
            return r.get("content", ""), None
        except Exception as e:
            err = repr(e); time.sleep(2 * (attempt + 1))
    return "", err


def run_sql(db, text):
    sql, how = bird.extract_sql(text)
    st, rows, err = bird.execute_full(db, sql)
    return {"sql": sql, "extract": how, "status": st, "err": err, "key": (frozenset(map(tuple, rows)) if st == "ok" else None)}


def vote(cands, use_retry, k):
    """cands: list of candidate dicts (index 0 = greedy). Returns chosen index."""
    pool = cands[: k + 1]
    groups = {}
    for i, c in enumerate(pool):
        r = c["after"] if (use_retry and c.get("after")) else c["before"]
        if r["status"] == "ok":
            groups.setdefault(r["key"], []).append(i)
    if not groups:
        return 0
    best = max(groups.values(), key=lambda idx: (len(idx), 0 in idx, -idx[0]))
    return best[0]


def process(url, tok, a, items, msgs, prompts):
    """Steps 1-4 for a block of questions. Returns (cands, n_failing). Every request is seeded, so splitting the
    questions into blocks gives the same results as one run."""
    jobs = [(qi, ci) for qi in range(len(items)) for ci in range(a.k + 1)]
    def g1(j):
        qi, ci = j
        if ci == 0:
            return gen(url, prompts[qi], a.max_tokens, 0.0, 1.0, 1, 0)
        return gen(url, prompts[qi], a.max_tokens, a.temperature, a.top_p, a.top_k, ci)
    with ThreadPoolExecutor(a.slots) as ex:
        outs = list(ex.map(g1, jobs))
    cands = [[None] * (a.k + 1) for _ in items]
    for (qi, ci), (txt, infra) in zip(jobs, outs):
        cands[qi][ci] = {"raw": txt, "infra": infra}
    def e1(j):
        qi, ci = j
        cands[qi][ci]["before"] = run_sql(items[qi]["db_path"], cands[qi][ci]["raw"])
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(e1, jobs))
    fails = [(qi, ci) for qi, ci in jobs if cands[qi][ci]["before"]["status"] != "ok"]
    def r1(j):
        qi, ci = j
        c = cands[qi][ci]
        convo = msgs[qi] + [{"role": "assistant", "content": c["raw"]},
                            {"role": "user", "content": REPAIR.format(err=c["before"]["err"] or c["before"]["status"])}]
        txt, infra = gen(url, bird.render(tok, convo), a.max_tokens, 0.0, 1.0, 1, 0)
        c["retry_raw"], c["retry_infra"] = txt, infra
        c["after"] = run_sql(items[qi]["db_path"], txt)
    with ThreadPoolExecutor(a.slots) as ex:
        list(ex.map(r1, fails))
    def correct(qi, r):
        gs, grows = bird.gold_result(items[qi]["db_path"], items[qi]["gold_sql"])
        return bool(gs == "ok" and r["status"] == "ok" and r["key"] == frozenset(map(tuple, grows)))
    for qi in range(len(items)):
        for c in cands[qi]:
            c["before_correct"] = correct(qi, c["before"])
            c["after_correct"] = correct(qi, c["after"]) if c.get("after") else c["before_correct"]
    return cands, len(fails)


def rows_for(a, items, cands):
    """Per-question record: every variant's 0/1 outcome (so blocks merge exactly) + all candidates."""
    out = []
    for qi, x in enumerate(items):
        cq = cands[qi]
        flags = {"greedy": cq[0]["before_correct"], "greedy+retry": cq[0]["after_correct"]}
        for k in range(0, a.k + 1):
            flags[f"vote@{k}"] = cq[vote(cq, False, k)]["before_correct"]
            flags[f"vote@{k}+retry"] = cq[vote(cq, True, k)]["after_correct"]
            flags[f"oracle@{k}+retry"] = any(c["after_correct"] for c in cq[: k + 1])
        ch = vote(cq, True, a.k)
        cs = [{"i": i, "raw": c["raw"], "sql": c["before"]["sql"], "status": c["before"]["status"], "err": c["before"]["err"],
               "correct": c["before_correct"], "retry_raw": c.get("retry_raw"),
               "retry_sql": (c.get("after") or {}).get("sql"), "retry_status": (c.get("after") or {}).get("status"),
               "retry_correct": c["after_correct"] if c.get("after") else None, "infra": c["infra"]} for i, c in enumerate(cq)]
        out.append({"id": x["id"], "db_id": x["db_id"], "difficulty": x.get("difficulty"), f"chosen@{a.k}+retry": ch,
                    "correct": cq[ch]["after_correct"], "flags": flags,
                    "n_failing": sum(c["before"]["status"] != "ok" for c in cq),
                    "n_infra": sum(bool(c["infra"]) for c in cq), "candidates": cs})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--hf-dir", required=True)
    ap.add_argument("--data", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--k", type=int, default=8); ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.8); ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--slots", type=int, default=16)
    ap.add_argument("--ctx-per-slot", type=int, default=12288); ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--llama-bin", default=LLAMA_BIN)
    ap.add_argument("--shard", default=None, help="i/n: contiguous block i of n (0-based); results are per-question so shards merge exactly")
    ap.add_argument("--chunk", type=int, default=48, help="checkpoint every N questions (a rerun skips finished chunks)")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.hf_dir)
    items = [json.loads(l) for l in open(a.data)]
    gc = Path(a.data).parent / "gold_cache" / (Path(a.data).stem + ".pkl")
    if gc.exists():
        print("gold cache:", bird.load_gold_cache(str(gc)), flush=True)
    if a.limit:
        items = items[: a.limit]
    if a.shard:
        si, sn = map(int, a.shard.split("/"))
        items = items[si * len(items) // sn:(si + 1) * len(items) // sn]
        print(f"shard {si}/{sn}: {len(items)} items", flush=True)
    msgs = [bird.messages(x["db_path"], x["question"], x.get("evidence")) for x in items]
    prompts = [bird.render(tok, m) for m in msgs]
    pdir = ROOT / "results" / "parts"; pdir.mkdir(parents=True, exist_ok=True)
    C = a.chunk or len(items)
    blocks = [(b, list(range(s0, min(s0 + C, len(items))))) for b, s0 in enumerate(range(0, len(items), C))]
    url = None; t0 = time.time(); rows = []
    for b, idx in blocks:
        name = f"{a.tag}-c{b}of{len(blocks)}.jsonl"; local = pdir / name
        if local.exists():
            rows += [json.loads(l) for l in open(local)]; print(f"chunk {b}: from checkpoint", flush=True); continue
        if url is None:
            url = start_server(a)
        bi = [items[i] for i in idx]
        cands, _ = process(url, tok, a, bi, [msgs[i] for i in idx], [prompts[i] for i in idx])
        rr = rows_for(a, bi, cands)
        with open(local, "w") as f:
            for r in rr: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        rows += rr; print(f"chunk {b}: done ({len(rr)} q, {time.time() - t0:.0f}s)", flush=True)
    t_all = time.time() - t0
    n = len(rows); assert n == len(items) and [r["id"] for r in rows] == [x["id"] for x in items]
    table = {k: sum(r["flags"][k] for r in rows) / n for k in rows[0]["flags"]}
    Path(ROOT / "results" / "preds").mkdir(parents=True, exist_ok=True); Path(ROOT / "results" / "summary").mkdir(exist_ok=True)
    with open(ROOT / "results" / "preds" / f"{a.tag}.jsonl", "w") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    by = {}
    for r in rows:
        by.setdefault(r.get("difficulty") or "all", []).append(r["correct"])
    summ = {"tag": a.tag, "model": a.model, "data": a.data, "data_sha256": hashlib.sha256(open(a.data, "rb").read()).hexdigest(),
            "n": n, "shard": a.shard, "chunk": a.chunk, "EX": table[f"vote@{a.k}+retry"], "variants": table,
            "by_difficulty": {k: {"n": len(v), "EX": sum(v) / len(v)} for k, v in sorted(by.items())},
            "n_candidates_failing": sum(r["n_failing"] for r in rows), "infra_errors": sum(r["n_infra"] for r in rows),
            "sampling": {"k": a.k, "temperature": a.temperature, "top_p": a.top_p, "top_k": a.top_k, "seeds": list(range(1, a.k + 1))},
            "greedy": {"temperature": 0, "top_k": 1, "seed": 0, "max_tokens": a.max_tokens},
            "total_wall_s_this_process": round(t_all, 1)}
    (ROOT / "results" / "summary" / f"{a.tag}.json").write_text(json.dumps(summ, indent=1))
    print("PIPELINE", json.dumps({k: round(100 * v, 2) for k, v in table.items()}), flush=True)


if __name__ == "__main__":
    main()
