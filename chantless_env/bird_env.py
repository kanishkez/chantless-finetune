"""Chantless environment for BIRD text-to-SQL (execution accuracy), modelled on chantless.env.bfcl.

Load with `env.module: bird_env` and this directory plus eval/ on PYTHONPATH; Chantless itself is unmodified. Tasks come from splits/search.jsonl and splits/select.jsonl: whole BIRD-train
databases held out of SFT; family = database, so no database spans splits. The real exam is BIRD dev, run outside
Chantless; Chantless's protocol still requires a non-empty exam split, so splits/exam_placeholder.jsonl (40 Spider-dev
questions on DBs used nowhere else) is passed in. Runs stop before the exam phase, so it is never scored.

Prompt rendering = Qwen3 chat template, enable_thinking=False (identical to eval/bird.py render()); one turn; greedy.
Verdict: predicted SQL result set == gold result set (official BIRD EX comparison), 30 s timeout per query.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import bird  # eval/bird.py
from chantless.env.bfcl import detect_dialect, render_chat_prompt, strip_thinking
from chantless.client import InfraError
from chantless.env.protocol import Episode, Task, Verdict


class BirdEnvironment:
    name = "bird-sql"
    version = "1"

    def __init__(self, hf_dir: str, split_files: list[str], max_tokens: int = 512, context: int = 12288,
                 concurrency: int = 1, kv_type: str = "f16", max_total_memory_bytes: int | None = None):
        from transformers import AutoTokenizer
        self.hf_dir = str(hf_dir)
        self.tok = AutoTokenizer.from_pretrained(self.hf_dir)
        self.dialect, self.stop = detect_dialect(self.tok)
        self.reasoning_effort = "none"   # -> enable_thinking=False in render_chat_prompt and the KL renderer
        self.enable_thinking = False
        self.max_tokens = int(max_tokens)
        self.budget = {"max_turns": 1, "max_tokens_per_turn": self.max_tokens}
        self.deployment = {"context": int(context), "concurrency": int(concurrency), "kv_type": str(kv_type),
                           "max_total_memory_bytes": max_total_memory_bytes}
        self._tasks: list[Task] = []
        for f in split_files:
            for line in open(f):
                r = json.loads(line)
                self._tasks.append(Task(id=r["id"], family=f"{r['split']}/{r['db_id']}", split=r["split"],
                                        prompt={"messages": bird.messages(r["db_path"], r["question"], r.get("evidence"))},
                                        meta={"db_path": r["db_path"], "gold_sql": r["gold_sql"], "db_id": r["db_id"]}))

    # --- prompt rendering (same call as eval/bird.py render) ---
    def render_prompt(self, task: Task) -> str:
        return render_chat_prompt(self.tok, task.prompt["messages"], self.dialect, reasoning_effort=self.reasoning_effort)

    def format_reference(self, task: Task) -> str:
        return bird.target_text(task.meta["gold_sql"])

    def tasks(self) -> list[Task]:
        return list(self._tasks)

    def sample_tasks(self, split: str, n: int, *, stratified: bool = True) -> list[Task]:
        """Deterministic, stratified by database: round-robin over DBs in sorted order."""
        pool = sorted((t for t in self._tasks if t.split == split), key=lambda t: t.id)
        if not stratified:
            return pool[: max(0, int(n))]
        by: dict[str, list[Task]] = {}
        for t in pool:
            by.setdefault(t.family, []).append(t)
        out, i = [], 0
        fams = sorted(by)
        while len(out) < n and any(i < len(by[f]) for f in fams):
            for f in fams:
                if i < len(by[f]) and len(out) < n:
                    out.append(by[f][i])
            i += 1
        return out

    def stats_texts(self, n: int = 200) -> list[str]:
        return [self.render_prompt(t) + self.format_reference(t) for t in self.sample_tasks("search", int(n))]

    # --- episode ---
    def run(self, task: Task, client: Any, seed: int, **_kw) -> Episode:
        t0 = time.time()
        msgs = list(task.prompt["messages"])
        prompt = self.render_prompt(task)
        bos = self.tok.bos_token
        if bos and prompt.startswith(bos):
            prompt = prompt[len(bos):]
        try:
            res = client.complete(prompt, seed=seed, max_tokens=self.max_tokens, stop=self.stop)
        except InfraError as e:
            return Episode(task.id, seed, msgs, None, None, [], 0, 0, time.time() - t0, str(e))
        raw = (res["text"] or "").strip()
        asst = strip_thinking(raw).strip() or raw
        return Episode(task_id=task.id, seed=seed, messages=msgs + [{"role": "assistant", "content": asst}], tools=None,
                       final_text=raw, finish_reasons=[res.get("finish_reason") or "stop"], n_turns=1,
                       completion_tokens=int(res.get("completion_tokens", 0)), wall_s=time.time() - t0)

    def verify(self, task: Task, episode: Episode) -> Verdict:
        if episode.infra_error:
            return Verdict(task.id, episode.seed, False, {}, infra_error=episode.infra_error)
        txt = episode.final_text or ""
        s = bird.score(task.meta["db_path"], task.meta["gold_sql"], txt)
        dets = {"premature_stop": any(r == "length" for r in episode.finish_reasons) or not txt.strip(),
                "token_garbage": "�" in txt}
        return Verdict(task.id, episode.seed, s["correct"], dets,
                       details={"extract": s["extract"], "pred_status": s["pred_status"], "pred_sql": s["pred_sql"][:500]})


def make_environment(**kw) -> BirdEnvironment:
    return BirdEnvironment(**kw)
