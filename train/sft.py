"""LoRA SFT of Qwen3-4B on BIRD-train (minus held-out DBs) + Spider train, completion-only loss (TRL).

Prompt = eval/bird.py render() of the same user message used at eval time (Qwen3 chat template, enable_thinking=False);
completion = gold SQL in a ```sql block + <|im_end|>. Loss only on the completion.
Max sequence length = smallest multiple of 256 covering >= 98% of examples; longer examples are dropped (reported).

usage: python train/sft.py --model work/Qwen3-4B --data splits/train.jsonl --out work/ft
Writes OUT/adapter/, OUT/merged/ (BF16, LoRA merged), OUT/train_meta.json, OUT/loss.jsonl
"""
import argparse, json, math, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
import bird  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--r", type=int, default=32); ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--bs", type=int, default=1); ap.add_argument("--accum", type=int, default=32)
    ap.add_argument("--cover", type=float, default=0.98); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--hub-repo", default=None, help="optional private HF repo, for resumable checkpoints")
    ap.add_argument("--save-steps", type=int, default=100)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    import torch, trl, peft, transformers
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
    from trl import SFTConfig, SFTTrainer
    from peft import LoraConfig

    tok = AutoTokenizer.from_pretrained(a.model)
    rows = [json.loads(l) for l in open(a.data)]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(a.workers) as ex:  # schema rendering hits sqlite; cached per DB
        prompts = list(ex.map(lambda r: bird.render(tok, bird.messages(r["db_path"], r["question"], r.get("evidence"))), rows))
    comps = [bird.target_text(r["gold_sql"]) + tok.eos_token for r in rows]
    lens = np.array([len(tok(p + c, add_special_tokens=False)["input_ids"]) for p, c in zip(prompts, comps)])
    max_len = int(math.ceil(np.quantile(lens, a.cover) / 256) * 256)
    keep = lens <= max_len
    print(f"examples {len(rows)}; token len p50 {int(np.median(lens))} p98 {int(np.quantile(lens, .98))} max {lens.max()}; "
          f"max_len {max_len}; dropped {int((~keep).sum())}", flush=True)
    ds = Dataset.from_dict({"prompt": [p for p, k in zip(prompts, keep) if k],
                            "completion": [c for c, k in zip(comps, keep) if k]}).shuffle(seed=a.seed)

    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa")
    lcfg = LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    total_steps = math.ceil(len(ds) / (a.bs * a.accum)) * a.epochs
    warmup = max(1, math.ceil(0.03 * total_steps))   # 3% warmup (TRL 1.20 has no warmup_ratio)
    cfg = SFTConfig(output_dir=str(out / "trainer"), num_train_epochs=a.epochs, learning_rate=a.lr,
                    lr_scheduler_type="cosine", warmup_steps=warmup, per_device_train_batch_size=a.bs,
                    gradient_accumulation_steps=a.accum, bf16=True, gradient_checkpointing=True,
                    logging_steps=10, report_to=[], seed=a.seed, max_length=max_len,
                    save_strategy="steps" if a.hub_repo else "no", save_steps=a.save_steps, save_total_limit=2,
                    push_to_hub=bool(a.hub_repo), hub_model_id=a.hub_repo, hub_private_repo=True,
                    hub_strategy="checkpoint",
                    completion_only_loss=True, dataloader_num_workers=2, remove_unused_columns=True)

    loss_f = open(out / "loss.jsonl", "a")

    class LossLog(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kw):
            if logs:
                loss_f.write(json.dumps({"step": state.global_step, **logs}) + "\n"); loss_f.flush()

    tr = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=lcfg, callbacks=[LossLog()])
    # sanity: decode exactly the tokens that receive loss (labels != -100) via TRL's own collator
    ex0 = tr.train_dataset[0]
    batch = tr.data_collator([ex0])
    lab = batch["labels"][0].tolist()
    loss_ids = [t for t in lab if t != -100]
    n_eos = loss_ids.count(tok.eos_token_id)
    print(f"loss-mask check: columns {list(ex0.keys())}; {len(loss_ids)} of {len(lab)} tokens get loss; "
          f"eos in loss tokens: {n_eos}; text: {tok.decode(loss_ids)!r}", flush=True)
    if len(loss_ids) == len(lab) or n_eos != 1:
        raise SystemExit("loss-mask check FAILED (prompt not masked or EOS count != 1)")
    resume = None
    if a.hub_repo:  # resume from the last pushed checkpoint, if any
        from huggingface_hub import HfApi, snapshot_download
        api = HfApi()
        if api.repo_exists(a.hub_repo) and any(f.startswith("last-checkpoint/") for f in api.list_repo_files(a.hub_repo)):
            d = snapshot_download(a.hub_repo, allow_patterns=["last-checkpoint/*"], local_dir=str(out / "hub"))
            resume = str(Path(d) / "last-checkpoint")
            st = json.load(open(Path(resume) / "trainer_state.json"))
            print(f"resuming from hub checkpoint at step {st['global_step']}", flush=True)
    loss_f.write(json.dumps({"event": "start", "resume": resume}) + "\n"); loss_f.flush()
    t0 = time.time()
    tr.train(resume_from_checkpoint=resume)
    train_s = time.time() - t0
    tr.model.save_pretrained(out / "adapter")
    if a.hub_repo:  # final adapter + logs
        from huggingface_hub import HfApi
        try:  # auto-generated README has a local base_model path the Hub rejects -> skip it; upload is best-effort
            HfApi().upload_folder(repo_id=a.hub_repo, folder_path=str(out / "adapter"), path_in_repo="final-adapter",
                                  ignore_patterns=["README.md"])
            HfApi().upload_file(repo_id=a.hub_repo, path_or_fileobj=str(out / "loss.jsonl"), path_in_repo="loss.jsonl")
        except Exception as e:
            print("final-adapter upload failed (continuing):", repr(e)[:300], flush=True)
    merged = tr.model.merge_and_unload()
    merged.save_pretrained(out / "merged", safe_serialization=True)
    tok.save_pretrained(out / "merged")
    meta = {"args": vars(a), "n_examples": len(rows), "n_used": int(keep.sum()), "n_dropped_len": int((~keep).sum()),
            "max_len": max_len, "len_p50": int(np.median(lens)), "len_p98": int(np.quantile(lens, .98)),
            "steps": tr.state.global_step, "train_sec": round(train_s), "final_loss": tr.state.log_history[-1],
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "trl": trl.__version__,
                         "peft": peft.__version__}, "gpu": torch.cuda.get_device_name(0),
            "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
    (out / "train_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print("done", json.dumps(meta, default=str), flush=True)


if __name__ == "__main__":
    main()
