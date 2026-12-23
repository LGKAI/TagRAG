#!/usr/bin/env python3
"""Proposal #1: TagRAG-Hybrid (Hybrid Domain Summary + Source Span Grounding).

Combines hierarchical domain-centric summaries from TagRAG v3 (global thematic vision)
with top raw source passages from NaiveRAG (exact names, dates, quotes) under the
EXACT SAME 3,200-token context budget and fixed Qwen3-4B (max_tokens=768) generator.

Key features:
  - Zero graph rebuild required: consumes existing `outputs/inference/tagrag_full.jsonl`
    and `outputs/inference/naiverag.jsonl` retrieved contexts directly.
  - `--dry-run-context` runs on local CPU in ~1 second to verify exact token budgeting
    and measure Group B Context Lexical Key-Fact Recall against Full (33/99) and NaiveRAG (64/99).
  - Full generation mode serves 84 Vietnamese questions via OpenAI-compatible vLLM
    with atomic JSONL checkpointing & resume support (`outputs/inference/tagrag_hybrid.jsonl`).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from stage4_evaluate import load_questions, score_key_fact_lexical  # noqa: E402
from llm_client import OpenAICompatibleClient, load_config, strip_thinking_tags  # noqa: E402

PROMPT_HYBRID_GENERATION = """—Vai trò—
Bạn là trợ lý nghiên cứu văn học và tư tưởng Hán–Việt trung đại, trả lời câu hỏi dựa trên hai nguồn tri thức bổ trợ: (1) Tóm tắt tri thức phân cấp theo nhãn miền (cung cấp khung tổng hợp toàn cục), và (2) Đoạn trích văn bản nguồn trực tiếp (cung cấp bằng chứng xác thực về tên tác giả, tác phẩm, niên đại và trích dẫn).

—Mục tiêu—
Hãy trả lời câu hỏi của người dùng bằng tiếng Việt một cách toàn diện, đa chiều và chặt chẽ:
1. Dùng phần Tóm tắt nhãn miền để tổ chức mạch lập luận bao quát và kết nối liên văn bản.
2. Đối chiếu chặt chẽ tên nhân vật, tác phẩm, mốc năm và sự kiện với phần Đoạn trích văn bản nguồn; ưu tiên thông tin trong Đoạn trích văn bản nguồn khi có khác biệt chi tiết.
3. Không suy diễn thông tin ngoài dữ liệu được cung cấp; nếu nguồn ghi là giả thuyết/khảo biện thì giữ nguyên mức độ dè dặt. Trình bày gọn gàng, đi thẳng trọng tâm bằng Markdown (tránh lặp mở đầu dài dòng).

—Câu hỏi—
{question}

—Ngữ cảnh hỗn hợp (Tóm tắt Nhãn Miền + Đoạn trích Nguồn)—
{context_data}
"""


def estimate_vi_tokens(text: str) -> int:
    """Match corpus_stats / tagrag_infer token estimation (~1.45x whitespace words)."""
    words = len((text or "").split())
    return int(round(words * 1.45))


def truncate_to_token_budget(text: str, max_tokens: int) -> str:
    """Truncate text cleanly at word boundary to stay within token budget."""
    if max_tokens <= 0:
        return ""
    words = (text or "").split()
    max_words = max(1, int(max_tokens / 1.45))
    if len(words) <= max_words:
        return (text or "").strip()
    return " ".join(words[:max_words]).rstrip() + " [...]"


def split_tagrag_blocks(retrieved_context: str) -> tuple[list[str], list[str]]:
    """Split TagRAG retrieved_context into (target_domain_blocks, ancestor_chain_blocks)."""
    raw = (retrieved_context or "").strip()
    if not raw:
        return [], []
    # Blocks start with lines like `[L2 | Mục tiêu] ...` or `[L1 | Chuỗi cha] ...`
    parts = re.split(r"(?m)(?=^\[L\d+\s*\|\s*)", raw)
    targets: list[str] = []
    chains: list[str] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if "Mục tiêu" in p.splitlines()[0]:
            targets.append(p)
        else:
            chains.append(p)
    return targets, chains


def split_naiverag_blocks(retrieved_context: str) -> list[str]:
    """Split NaiveRAG retrieved_context into individual `[Đoạn k | ...]` chunk blocks."""
    raw = (retrieved_context or "").strip()
    if not raw:
        return []
    parts = re.split(r"(?m)(?=^\[Đoạn\s+\d+\s*\|)", raw)
    return [p.strip() for p in parts if p.strip()]


def build_hybrid_context(
    tagrag_context: str,
    naiverag_context: str,
    *,
    max_context_tokens: int = 3200,
    summary_budget: int = 1200,
    chunk_budget: int = 2000,
) -> dict[str, Any]:
    """Interleave TagRAG target domain summaries + NaiveRAG source chunks within 3,200 tokens.

    Allocation strategy (designed to preserve both global vision & local exact facts):
      1. Add primary TagRAG target summaries (`[Mục tiêu]`) up to `summary_budget` (~1,200 tok).
      2. Add ranked NaiveRAG raw source chunks (`[Đoạn 1..k]`) up to remaining `max_context_tokens`
         (at least `chunk_budget` = ~2,000 tok, plus any unused summary budget).
      3. If budget still remains, backfill highest-priority TagRAG ancestor chain summaries.
    """
    target_blocks, chain_blocks = split_tagrag_blocks(tagrag_context)
    chunk_blocks = split_naiverag_blocks(naiverag_context)

    selected_summaries: list[str] = []
    used_summary_tok = 0

    for blk in target_blocks:
        t = estimate_vi_tokens(blk)
        if used_summary_tok + t <= summary_budget:
            selected_summaries.append(blk)
            used_summary_tok += t
        elif not selected_summaries:
            selected_summaries.append(truncate_to_token_budget(blk, summary_budget))
            used_summary_tok = estimate_vi_tokens(selected_summaries[-1])
            break

    # Remaining budget goes to verbatim source spans (minimum chunk_budget if total allows)
    avail_for_chunks = max(chunk_budget, max_context_tokens - used_summary_tok)
    avail_for_chunks = min(avail_for_chunks, max_context_tokens - used_summary_tok)

    selected_chunks: list[str] = []
    used_chunk_tok = 0
    for blk in chunk_blocks:
        t = estimate_vi_tokens(blk)
        if used_chunk_tok + t <= avail_for_chunks:
            selected_chunks.append(blk)
            used_chunk_tok += t
        else:
            rem = avail_for_chunks - used_chunk_tok
            if rem >= 180:
                selected_chunks.append(truncate_to_token_budget(blk, rem))
                used_chunk_tok += estimate_vi_tokens(selected_chunks[-1])
            break

    # Backfill ancestor chain context if room remains (>150 tokens)
    selected_chains: list[str] = []
    used_chain_tok = 0
    rem_total = max_context_tokens - (used_summary_tok + used_chunk_tok)
    for blk in chain_blocks:
        t = estimate_vi_tokens(blk)
        if t <= rem_total - used_chain_tok:
            selected_chains.append(blk)
            used_chain_tok += t
        else:
            break

    sections: list[str] = []
    if selected_summaries or selected_chains:
        sections.append(
            "### Phần 1: Tóm tắt Tri thức Nhãn Miền Phân Cấp (TagRAG)\n\n"
            + "\n\n".join(selected_summaries + selected_chains)
        )
    if selected_chunks:
        sections.append(
            "### Phần 2: Đoạn trích Văn bản Nguồn Đối Chứng (Source Spans)\n\n"
            + "\n\n".join(selected_chunks)
        )

    hybrid_text = "\n\n---\n\n".join(sections).strip()
    return {
        "context_text": hybrid_text,
        "context_est_tokens": estimate_vi_tokens(hybrid_text),
        "summary_tokens": used_summary_tok + used_chain_tok,
        "chunk_tokens": used_chunk_tok,
        "num_target_domains": len(selected_summaries),
        "num_chain_domains": len(selected_chains),
        "num_source_chunks": len(selected_chunks),
    }


def load_by_qid(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if row.get("qid"):
                    out[row["qid"]] = row
    return out


def evaluate_context_coverage(
    questions: list[dict[str, Any]],
    tagrag_rows: dict[str, dict[str, Any]],
    naiverag_rows: dict[str, dict[str, Any]],
    *,
    max_context_tokens: int = 3200,
    summary_budget: int = 1200,
    chunk_budget: int = 2000,
) -> dict[str, Any]:
    """Measure pre-generation Group B Context Lexical Key-Fact Recall across 99 facts."""
    group_b = [q for q in questions if q.get("group") == "B"]
    total_facts = sum(len(q.get("key_facts", [])) for q in group_b)

    hits_full = 0
    hits_naive = 0
    hits_hybrid = 0
    hybrid_tokens_all: list[int] = []
    hybrid_summary_toks: list[int] = []
    hybrid_chunk_toks: list[int] = []

    for q in questions:
        qid = q["qid"]
        h = build_hybrid_context(
            tagrag_rows[qid].get("retrieved_context", ""),
            naiverag_rows[qid].get("retrieved_context", ""),
            max_context_tokens=max_context_tokens,
            summary_budget=summary_budget,
            chunk_budget=chunk_budget,
        )
        hybrid_tokens_all.append(h["context_est_tokens"])
        hybrid_summary_toks.append(h["summary_tokens"])
        hybrid_chunk_toks.append(h["chunk_tokens"])

        if q.get("group") == "B":
            for fact in q.get("key_facts", []):
                if score_key_fact_lexical(fact, tagrag_rows[qid].get("retrieved_context", ""))["matched"]:
                    hits_full += 1
                if score_key_fact_lexical(fact, naiverag_rows[qid].get("retrieved_context", ""))["matched"]:
                    hits_naive += 1
                if score_key_fact_lexical(fact, h["context_text"])["matched"]:
                    hits_hybrid += 1

    return {
        "max_context_tokens": max_context_tokens,
        "summary_budget": summary_budget,
        "chunk_budget": chunk_budget,
        "num_questions": len(questions),
        "avg_hybrid_context_tokens": round(sum(hybrid_tokens_all) / max(1, len(hybrid_tokens_all)), 1),
        "avg_summary_tokens": round(sum(hybrid_summary_toks) / max(1, len(hybrid_summary_toks)), 1),
        "avg_chunk_tokens": round(sum(hybrid_chunk_toks) / max(1, len(hybrid_chunk_toks)), 1),
        "group_b_total_facts": total_facts,
        "context_lexical_hits": {
            "tagrag_full": hits_full,
            "naiverag": hits_naive,
            "tagrag_hybrid": hits_hybrid,
        },
        "context_lexical_recall_pct": {
            "tagrag_full": round(hits_full / max(1, total_facts) * 100, 2),
            "naiverag": round(hits_naive / max(1, total_facts) * 100, 2),
            "tagrag_hybrid": round(hits_hybrid / max(1, total_facts) * 100, 2),
        },
    }


def run_hybrid_inference(
    questions: list[dict[str, Any]],
    tagrag_rows: dict[str, dict[str, Any]],
    naiverag_rows: dict[str, dict[str, Any]],
    client: OpenAICompatibleClient,
    *,
    out_jsonl: Path,
    stats_json: Path,
    max_context_tokens: int = 3200,
    summary_budget: int = 1200,
    chunk_budget: int = 2000,
    max_tokens: int = 768,
    concurrency: int = 6,
    limit_questions: int | None = None,
) -> dict[str, Any]:
    """Run TagRAG-Hybrid generation over 84 questions with per-question checkpoint/resume."""
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    target_qs = questions[:limit_questions] if limit_questions else questions

    done_qids: set[str] = set()
    if out_jsonl.is_file():
        done_qids = set(load_by_qid(out_jsonl).keys())

    todo = [q for q in target_qs if q["qid"] not in done_qids]
    print(f"[TagRAG-Hybrid] {len(done_qids)} already done, {len(todo)} remaining.")

    write_lock = threading.Lock()
    t_wall0 = time.perf_counter()

    def answer_one(q: dict[str, Any]) -> dict[str, Any]:
        qid = q["qid"]
        h = build_hybrid_context(
            tagrag_rows[qid].get("retrieved_context", ""),
            naiverag_rows[qid].get("retrieved_context", ""),
            max_context_tokens=max_context_tokens,
            summary_budget=summary_budget,
            chunk_budget=chunk_budget,
        )
        prompt = PROMPT_HYBRID_GENERATION.format(
            question=q["question"],
            context_data=h["context_text"],
        )
        t0 = time.perf_counter()
        raw = client.complete(prompt, max_tokens=max_tokens)
        ans = strip_thinking_tags(raw)
        elapsed = time.perf_counter() - t0
        return {
            "qid": qid,
            "method": "tagrag_hybrid",
            "answer": ans,
            "retrieved_context": h["context_text"],
            "latency_sec": round(elapsed, 4),
            "llm_calls": 1,
            "context_est_tokens": h["context_est_tokens"],
            "summary_tokens": h["summary_tokens"],
            "chunk_tokens": h["chunk_tokens"],
            "num_target_domains": h["num_target_domains"],
            "num_chain_domains": h["num_chain_domains"],
            "num_source_chunks": h["num_source_chunks"],
        }

    if todo:
        completed = 0
        with out_jsonl.open("a", encoding="utf-8") as fout:
            with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
                futs = {pool.submit(answer_one, q): q["qid"] for q in todo}
                for fut in as_completed(futs):
                    row = fut.result()
                    with write_lock:
                        fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                        fout.flush()
                        completed += 1
                        if completed % 10 == 0 or completed == len(todo):
                            print(f"  [TagRAG-Hybrid] {completed}/{len(todo)} ({time.perf_counter()-t_wall0:.1f}s)")

    # Sort final JSONL deterministically by qid order
    all_by_qid = load_by_qid(out_jsonl)
    ordered = [all_by_qid[q["qid"]] for q in target_qs if q["qid"] in all_by_qid]
    with out_jsonl.open("w", encoding="utf-8") as fout:
        for row in ordered:
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    latencies = sorted(r["latency_sec"] for r in ordered)
    n = max(1, len(latencies))
    stats = {
        "method": "tagrag_hybrid",
        "model": client.model,
        "num_questions": len(ordered),
        "max_context_tokens": max_context_tokens,
        "summary_budget": summary_budget,
        "chunk_budget": chunk_budget,
        "max_tokens": max_tokens,
        "wall_elapsed_sec": round(time.perf_counter() - t_wall0, 4),
        "latency_sec": {
            "avg": round(sum(latencies) / n, 4),
            "median": round(latencies[n // 2], 4) if latencies else 0.0,
            "p95": round(latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))], 4) if latencies else 0.0,
        },
        "avg_context_est_tokens": round(
            sum(r["context_est_tokens"] for r in ordered) / n, 1
        ),
        "llm_stats": client.get_stats(),
    }
    stats_json.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Run TagRAG-Hybrid (Summary + Source Span Grounding).")
    p.add_argument("--config", default="config.json")
    p.add_argument("--questions", default="data/eval/eval_questions.jsonl")
    p.add_argument("--tagrag-input", default="outputs/inference/tagrag_full.jsonl")
    p.add_argument("--naiverag-input", default="outputs/inference/naiverag.jsonl")
    p.add_argument("--output", default="outputs/inference/tagrag_hybrid.jsonl")
    p.add_argument("--stats-output", default="outputs/inference/tagrag_hybrid_stats.json")
    p.add_argument("--context-report", default="outputs/analysis/tagrag_hybrid_context_check.json")
    p.add_argument("--max-context-tokens", type=int, default=3200)
    p.add_argument("--summary-budget", type=int, default=1200)
    p.add_argument("--chunk-budget", type=int, default=2000)
    p.add_argument("--max-tokens", type=int, default=768)
    p.add_argument("--concurrency", type=int, default=6)
    p.add_argument("--limit-questions", type=int, default=0)
    p.add_argument(
        "--dry-run-context",
        action="store_true",
        help="CPU-only check: build hybrid contexts and evaluate Group B context fact coverage.",
    )
    args = p.parse_args(argv)

    questions = load_questions(Path(args.questions))
    tagrag_rows = load_by_qid(Path(args.tagrag_input))
    naiverag_rows = load_by_qid(Path(args.naiverag_input))

    ctx_stats = evaluate_context_coverage(
        questions,
        tagrag_rows,
        naiverag_rows,
        max_context_tokens=args.max_context_tokens,
        summary_budget=args.summary_budget,
        chunk_budget=args.chunk_budget,
    )
    ctx_out = Path(args.context_report)
    ctx_out.parent.mkdir(parents=True, exist_ok=True)
    ctx_out.write_text(json.dumps(ctx_stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== HYBRID CONTEXT COVERAGE CHECK (CPU) ===")
    print(json.dumps(ctx_stats, ensure_ascii=False, indent=2))

    if args.dry_run_context:
        return

    cfg = load_config(args.config)
    client = OpenAICompatibleClient(cfg["llm"])
    stats = run_hybrid_inference(
        questions,
        tagrag_rows,
        naiverag_rows,
        client,
        out_jsonl=Path(args.output),
        stats_json=Path(args.stats_output),
        max_context_tokens=args.max_context_tokens,
        summary_budget=args.summary_budget,
        chunk_budget=args.chunk_budget,
        max_tokens=args.max_tokens,
        concurrency=args.concurrency,
        limit_questions=args.limit_questions or None,
    )
    print("=== HYBRID INFERENCE STATS ===")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
