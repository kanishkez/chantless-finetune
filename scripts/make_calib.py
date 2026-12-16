"""Calibration text for the imatrix: training-split examples only, rendered exactly as in SFT (prompt + gold completion).
Seeded sample of N examples, skipping prompts > MAX_TOK tokens (works_cycles) so chunks stay representative.
usage: python scripts/make_calib.py splits/train.jsonl OUT.txt [N=600]"""
import json, random, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
import bird  # noqa: E402
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(ROOT / "work/Qwen3-4B")
rows = [json.loads(l) for l in open(sys.argv[1])]
random.Random(20261211).shuffle(rows)
N, MAX_TOK, out = int(sys.argv[3]) if len(sys.argv) > 3 else 600, 6144, []
for r in rows:
    t = bird.render(tok, bird.messages(r["db_path"], r["question"], r.get("evidence")), bird.target_text(r["gold_sql"]))
    if len(tok(t, add_special_tokens=False)["input_ids"]) <= MAX_TOK:
        out.append(t)
    if len(out) == N:
        break
open(sys.argv[2], "w").write("\n".join(out))
print("calib examples", len(out), "chars", sum(map(len, out)), "sources", {s: sum(1 for r in rows[:len(out)] if r["source"] == s) for s in ("bird_train", "spider_train")})
