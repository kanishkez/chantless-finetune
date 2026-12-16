"""Text-to-SQL EX eval of one model on a split, served by Chantless's pinned llama.cpp (llama-server, raw /completion).

Prompts are rendered with the HF tokenizer's Qwen3 chat template (enable_thinking=False) by eval/bird.py, the same
renderer used for SFT and for the Chantless environment. Greedy (temp 0, top_k 1), fixed seed and max tokens.

usage: python eval/run_eval.py --model M.gguf --hf-dir TOK_DIR --data splits/dev.jsonl --tag NAME
           [--limit 50] [--slots 16] [--ctx-per-slot 12288] [--max-tokens 512] [--gold-self-check]
Writes results/preds/<tag>.jsonl and results/summary/<tag>.json
"""
from __future__ import annotations

import argparse, atexit, hashlib, json, os, socket, subprocess, sys, time, urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
import bird  # noqa: E402

LLAMA_BIN = os.environ.get("LLAMA_BIN", str(ROOT / "work/toolchain/llama-afe77e18/build/bin"))


def start_server(a):
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    (ROOT / "logs").mkdir(exist_ok=True)
    log = open(ROOT / "logs" / f"llama-server-{a.tag}.log", "w")
    env = dict(os.environ, LD_LIBRARY_PATH=f"{a.llama_bin}:{os.environ.get('LD_LIBRARY_PATH', '')}")
    proc = subprocess.Popen([f"{a.llama_bin}/llama-server", "-m", a.model, "--host", "127.0.0.1", "--port", str(port),
                             "-c", str(a.ctx_per_slot * a.slots), "-np", str(a.slots), "-ngl", "999", "-fa", "on",
                             "--no-webui", "--seed", "0"], stdout=log, stderr=subprocess.STDOUT, env=env)
    atexit.register(proc.terminate)
    url = f"http://127.0.0.1:{port}"
    for _ in range(900):
        try:
            if json.load(urllib.request.urlopen(url + "/health", timeout=2)).get("status") == "ok":
                return url
        except Exception:
            pass
        if proc.poll() is not None:
            raise SystemExit(f"llama-server exited, see logs/llama-server-{a.tag}.log")
        time.sleep(1)
    raise SystemExit("llama-server did not become healthy")


def complete(url, prompt, max_tokens):
    body = json.dumps({"prompt": prompt, "n_predict": max_tokens, "temperature": 0.0, "top_k": 1, "seed": 0,
                       "cache_prompt": False, "return_tokens": False}).encode()
    for attempt in range(3):
        try:
            req = urllib.request.Request(url + "/completion", body, {"Content-Type": "application/json"})
            r = json.load(urllib.request.urlopen(req, timeout=900))
            t = r.get("timings", {})
            return {"text": r.get("content", ""), "stop_type": r.get("stop_type"), "n_prompt": r.get("tokens_evaluated"),
                    "n_gen": t.get("predicted_n"), "gen_tps": t.get("predicted_per_second"), "infra": None}
        except Exception as e:  # infra error: retried, never scored as a model failure without being logged
            err = repr(e); time.sleep(2 * (attempt + 1))
    return {"text": "", "stop_type": None, "n_prompt": None, "n_gen": 0, "gen_tps": None, "infra": err}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--hf-dir", required=True)
    ap.add_argument("--data", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--slots", type=int, default=16)
    ap.add_argument("--ctx-per-slot", type=int, default=12288); ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--llama-bin", default=LLAMA_BIN); ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--gold-self-check", action="store_true", help="score gold SQL as the prediction (no model)")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.hf_dir)
    items = [json.loads(l) for l in open(a.data)]
    gc = Path(a.data).parent / "gold_cache" / (Path(a.data).stem + ".pkl")
    print("gold cache:", bird.load_gold_cache(str(gc)) if gc.exists() else "none (gold executed on the fly)", flush=True)
    if a.limit:
        items = items[: a.limit]
    prompts = [bird.render(tok, bird.messages(x["db_path"], x["question"], x.get("evidence"))) for x in items]
    n_tok = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts]
    too_long = sum(n + a.max_tokens > a.ctx_per_slot for n in n_tok)
    print(f"{len(items)} items; prompt tokens max {max(n_tok)} mean {sum(n_tok) / len(n_tok):.0f}; over ctx {too_long}", flush=True)

    t0 = time.time()
    if a.gold_self_check:
        gens = [{"text": bird.target_text(x["gold_sql"]), "stop_type": "gold", "n_prompt": None, "n_gen": 0,
                 "gen_tps": None, "infra": None} for x in items]
    else:
        url = start_server(a)
        with ThreadPoolExecutor(a.slots) as ex:
            gens = list(ex.map(lambda p: complete(url, p, a.max_tokens), prompts))
    t_gen = time.time() - t0
    with ThreadPoolExecutor(16) as ex:
        scores = list(ex.map(lambda xg: bird.score(xg[0]["db_path"], xg[0]["gold_sql"], xg[1]["text"]), zip(items, gens)))

    out = Path(a.out); (out / "preds").mkdir(parents=True, exist_ok=True); (out / "summary").mkdir(exist_ok=True)
    with open(out / "preds" / f"{a.tag}.jsonl", "w") as f:
        for x, g, s, n in zip(items, gens, scores, n_tok):
            f.write(json.dumps({"id": x["id"], "db_id": x["db_id"], "difficulty": x.get("difficulty"), "prompt_tokens": n,
                                "raw": g["text"], "stop_type": g["stop_type"], "n_gen": g["n_gen"], "infra": g["infra"], **s},
                               ensure_ascii=False) + "\n")
    by = defaultdict(list)
    for x, s in zip(items, scores):
        by[x.get("difficulty") or "all"].append(s["correct"])
    n = len(scores)
    tps = [g["gen_tps"] for g in gens if g["gen_tps"]]
    summ = {
        "tag": a.tag, "model": a.model, "model_bytes": os.path.getsize(a.model) if os.path.exists(a.model) else None,
        "data": a.data, "data_sha256": hashlib.sha256(open(a.data, "rb").read()).hexdigest(), "n": n,
        "EX": sum(s["correct"] for s in scores) / n,
        "exec_error_rate": sum(s["pred_status"] != "ok" for s in scores) / n,
        "pred_status": dict(Counter(s["pred_status"] for s in scores)),
        "extract": dict(Counter(s["extract"] for s in scores)),
        "gold_not_ok": dict(Counter(s["gold_status"] for s in scores if s["gold_status"] != "ok")),
        "stop_type": dict(Counter(g["stop_type"] for g in gens)), "infra_errors": sum(bool(g["infra"]) for g in gens),
        "by_difficulty": {k: {"n": len(v), "EX": sum(v) / len(v)} for k, v in sorted(by.items())},
        "prompt_tokens": {"max": max(n_tok), "mean": sum(n_tok) / n, "over_ctx": too_long},
        "gen_tps_mean_concurrent": (sum(tps) / len(tps)) if tps else None, "gen_wall_s": round(t_gen, 1),
        "decoding": {"temperature": 0, "top_k": 1, "seed": 0, "max_tokens": a.max_tokens, "slots": a.slots},
    }
    (out / "summary" / f"{a.tag}.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: summ[k] for k in ("tag", "n", "EX", "exec_error_rate", "extract", "by_difficulty", "gold_not_ok")}), flush=True)


if __name__ == "__main__":
    main()
