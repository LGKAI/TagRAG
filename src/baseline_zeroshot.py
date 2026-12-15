#!/usr/bin/env python3
"""Zero-Shot LLM QA Baseline (direct parametric answering with Qwen3-4B / MockLLMClient)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from openai_llm_client import MockLLMClient, OpenAICompatibleClient, load_config  # noqa: E402
from prompts_vi import PROMPT_ZEROSHOT_QA  # noqa: E402
from tagrag_infer import summarize_latencies  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Zero-Shot QA baseline.")
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--questions", type=Path, default=None)
    parser.add_argument("--outputs-dir", type=Path, default=None)
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    questions_path = args.questions or Path(cfg["paths"]["questions_file"])
    outputs_dir = args.outputs_dir or Path(cfg["paths"]["outputs_dir"]) / "inference"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    questions = [json.loads(l) for l in questions_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit is not None:
        questions = questions[: args.limit]

    client: Any = MockLLMClient() if args.mock else OpenAICompatibleClient(cfg["llm"])
    client.reset_stats()
    workers = 1 if args.mock else max(1, min(getattr(client, "concurrency", 8), len(questions)))

    prompts = [PROMPT_ZEROSHOT_QA.format(question=q["question"]) for q in questions]
    results: list[dict[str, Any] | None] = [None] * len(questions)
    t_wall0 = time.perf_counter()

    def _infer_one(idx: int) -> tuple[int, str, float]:
        t0 = time.perf_counter()
        ans = client.complete(prompts[idx], max_tokens=args.max_tokens)
        return idx, ans, round(time.perf_counter() - t0, 4)

    done = 0
    if workers <= 1:
        for idx in range(len(questions)):
            i, ans, dt = _infer_one(idx)
            results[i] = {
                "qid": questions[i]["qid"],
                "method": "zeroshot",
                "answer": ans,
                "retrieved_context": "",
                "latency_sec": dt,
                "llm_calls": 1,
                "context_est_tokens": 0,
            }
            done += 1
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_infer_one, idx) for idx in range(len(questions))]
            for fut in as_completed(futs):
                i, ans, dt = fut.result()
                results[i] = {
                    "qid": questions[i]["qid"],
                    "method": "zeroshot",
                    "answer": ans,
                    "retrieved_context": "",
                    "latency_sec": dt,
                    "llm_calls": 1,
                    "context_est_tokens": 0,
                }
                done += 1
                if done % 20 == 0 or done == len(questions):
                    print(f"[zeroshot] {done}/{len(questions)} done", flush=True)

    wall_sec = round(time.perf_counter() - t_wall0, 4)
    rows = [r for r in results if r is not None]
    (outputs_dir / "zeroshot.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )

    stats = {
        "method": "zeroshot",
        "model": "MockLLMClient" if args.mock else cfg["llm"]["model"],
        "num_questions": len(rows),
        "max_tokens": args.max_tokens,
        "wall_elapsed_sec": wall_sec,
        "latency_sec": summarize_latencies([r["latency_sec"] for r in rows]),
        "avg_context_est_tokens": 0.0,
        "llm_stats": client.get_stats(),
    }
    (outputs_dir / "zeroshot_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[zeroshot] Saved {len(rows)} answers and zeroshot_stats.json to {outputs_dir}", flush=True)


if __name__ == "__main__":
    main()
