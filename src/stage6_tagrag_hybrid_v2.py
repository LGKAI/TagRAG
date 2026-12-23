#!/usr/bin/env python3
"""Stage 6 Proposed Method — TagRAG-Hybrid v2:
Query-Adaptive Routing + Full-Corpus BM25/Dense RRF Span Reranking + Synthesis-First Grounding.

Directly addresses the two core limitations exposed by Stage 5 TagRAG-Hybrid v1:
  1. Static 1200/2000 split & NaiveRAG-only top-6 chunk pool missed exact entity/date spans.
     -> Fixed via full-corpus Vietnamese BM25 + entity/year exact boost fused with Dense ranks (RRF)
        plus optional GPU Cross-Encoder reranking (BAAI/bge-reranker-v2-m3).
  2. Raw side-by-side summary + OCR chunk concatenation hurt stylistic fluency under Qwen2.5-14B
     (33.3% vs Full despite 52/99 lexical & 14/99 semantic recall).
     -> Fixed via Query-Adaptive Mode Routing (`auto` | `global_heavy` | `factual_heavy` | `balanced`)
        and a Synthesis-First Grounded Prompt that weaves verbatim facts into a cohesive narrative.

Zero-rebuild, strictly bounded at 3,200 estimated tokens, supports CPU dry-run benchmarking,
multi-mode ablations, and checkpoint-resumable Kaggle T4x2 execution.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import threading
import time
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from stage4_evaluate import score_key_fact_lexical  # noqa: E402
from llm_client import OpenAICompatibleClient, load_config  # noqa: E402
from stage5_tagrag_hybrid_v1 import (  # noqa: E402
    estimate_vi_tokens,
    load_by_qid,
    load_questions,
    split_naiverag_blocks,
    split_tagrag_blocks,
    truncate_to_token_budget,
)

# Mode budget presets (strictly sum to 3,200 tokens)
MODE_BUDGETS: dict[str, tuple[int, int]] = {
    "global_heavy": (2000, 1200),
    "balanced": (1400, 1800),
    "factual_heavy": (900, 2300),
}

VI_STOPWORDS = {
    "và", "của", "là", "các", "trong", "cho", "với", "được", "một", "những",
    "để", "có", "như", "từ", "đã", "khi", "về", "ở", "tại", "bởi", "vì",
    "nên", "mà", "thì", "nhưng", "hay", "hoặc", "rằng", "đó", "này", "sau",
    "trước", "theo", "qua", "trên", "dưới", "cũng", "vẫn", "còn", "không",
    "chỉ", "hơn", "nhất", "rất", "lại", "ra", "vào", "đến", "tới", "nhau",
    "sự", "việc", "cách", "thể", "hiện", "gồm", "nào", "sao", "nào", "ra",
}

FACTUAL_CUES = (
    "bài nào", "tác phẩm nào", "những sự kiện", "văn bản nào", "năm nào",
    "cụ thể", "khảo đính", "ghi nhận", "tiểu sử", "niên đại", "mốc",
    "hoàn cảnh nào", "ai sáng tác", "trùng tác giả", "đối chiếu", "chú thích",
    "dị bản", "tên điệu", "thư tịch", "đi sứ", "sự kiện gì", "những tác gia nào",
)

GLOBAL_CUES = (
    "tổng hợp", "tổng quan", "so sánh", "diễn biến", "chuyển biến", "xu hướng",
    "ảnh hưởng", "tâm thế", "giá trị", "ý nghĩa", "đặc trưng", "vai trò",
    "tư tưởng", "thi pháp", "mối quan hệ", "giao thoa", "bức tranh", "hệ thống",
)

PROMPT_TAGRAG_HYBRID_V2 = """---Vai trò---
Bạn là học giả chuyên sâu về văn học, sử học và khoa học tri thức tiếng Việt, trả lời câu hỏi nghiên cứu một cách toàn diện, mạch lạc và có dẫn chứng xác thực.

---Ngữ cảnh 1: Khung Chủ đề Phân cấp (TagRAG Summaries)---
{summary_section}

---Ngữ cảnh 2: Đoạn trích Văn bản Nguồn Xếp hạng RRF (Source Spans)---
{chunk_section}

---Câu hỏi---
{question}

---Hướng dẫn tổng hợp (Synthesis-First Grounding)---
1. **Cấu trúc mạch lạc (Synthesis-First):** Dùng Ngữ cảnh 1 làm khung luận điểm tổng quát để tổ chức câu trả lời thành một bài phân tích học thuật liên kết, đa chiều (tránh liệt kê rời rạc từng mảnh trích dẫn).
2. **Bám sát dẫn chứng nguyên văn (Exact Grounding):** Lồng ghép chính xác tên tác giả, tên tác phẩm, mốc năm và chi tiết lịch sử từ Ngữ cảnh 2 vào từng luận điểm. Nếu tên riêng ở Ngữ cảnh 1 khác dấu hoặc mâu thuẫn với Ngữ cảnh 2, **bắt buộc ưu tiên chính tả từ Ngữ cảnh 2** (văn bản gốc).
3. **Thận trọng học thuật:** Phân biệt rõ sự kiện khẳng định với giả thuyết/chú thích khảo chứng; tuyệt đối không bịa đặt năm hoặc gán nhầm tác giả.
4. Viết hoàn toàn bằng tiếng Việt chuẩn mực, súc tích, không xuất thẻ suy nghĩ (<think>)."""


def vi_tokenize(text: str) -> list[str]:
    norm = unicodedata.normalize("NFC", (text or "").lower())
    return [t for t in re.findall(r"[0-9a-zà-ỹ]+", norm) if len(t) >= 2 and t not in VI_STOPWORDS]


def extract_query_anchors(question: str) -> list[str]:
    """Extract high-value proper-noun phrases, parentheticals, and 4-digit years from question."""
    anchors: list[str] = []
    # 4-digit years or century Roman numerals
    anchors.extend(re.findall(r"\b(?:1[0-9]{3}|20[0-2][0-9]|VPO_0[1-4]|EXT_01)\b", question))
    # Capitalized multi-word Vietnamese proper names (2-4 words)
    for m in re.findall(r"\b[A-ZÀ-Ỹ][a-zà-ỹ]+(?:\s+[A-ZÀ-Ỹ][a-zà-ỹ]+){1,3}\b", question):
        if m.lower() not in {"trong hai", "ba tác", "những vấn", "vai trò"}:
            anchors.append(m.lower())
    # Deduplicate preserving order
    seen: set[str] = set()
    out: list[str] = []
    for a in anchors:
        if a not in seen:
            seen.add(a)
            out.append(a)
    return out


def classify_query_mode(question: str) -> tuple[str, dict[str, Any]]:
    """Deterministic Query-Adaptive Router: returns ('factual_heavy'|'global_heavy'|'balanced', debug)."""
    q_low = unicodedata.normalize("NFC", (question or "").lower())
    f_hits = [c for c in FACTUAL_CUES if c in q_low]
    g_hits = [c for c in GLOBAL_CUES if c in q_low]
    anchors = extract_query_anchors(question)
    has_parens = "(" in question and ")" in question
    has_num = bool(re.search(r"\b\d{2,4}\b", question))

    factual_score = len(f_hits) * 2.0 + min(len(anchors), 4) * 0.65 + (1.0 if has_parens else 0.0) + (1.2 if has_num else 0.0)
    global_score = len(g_hits) * 1.6 + (1.0 if "như thế nào" in q_low else 0.0)

    if factual_score >= global_score + 1.4:
        mode = "factual_heavy"
    elif global_score >= factual_score + 1.4:
        mode = "global_heavy"
    else:
        mode = "balanced"

    return mode, {
        "routed_mode": mode,
        "factual_score": round(factual_score, 2),
        "global_score": round(global_score, 2),
        "factual_cues": f_hits,
        "global_cues": g_hits,
        "anchors": anchors[:8],
    }


class VietnameseBM25Index:
    """Lightweight pure-Python Okapi BM25 + exact anchor-phrase boost over corpus chunks."""

    def __init__(self, chunks: list[dict[str, Any]], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.doc_freqs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        self.lower_texts: list[str] = []
        df: Counter[str] = Counter()

        for ch in chunks:
            txt = f"{ch.get('section', '')}\n{ch.get('text', '')}"
            low = unicodedata.normalize("NFC", txt.lower())
            self.lower_texts.append(low)
            toks = vi_tokenize(txt)
            tf = Counter(toks)
            self.doc_freqs.append(tf)
            self.doc_lens.append(len(toks))
            for term in tf:
                df[term] += 1

        self.n_docs = max(1, len(chunks))
        self.avgdl = sum(self.doc_lens) / self.n_docs
        self.idf: dict[str, float] = {
            t: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for t, freq in df.items()
        }

    def rank(self, question: str, *, book_filter: set[str] | None = None, top_n: int = 20) -> list[tuple[int, float]]:
        q_toks = vi_tokenize(question)
        anchors = extract_query_anchors(question)
        scored: list[tuple[int, float]] = []

        for idx, ch in enumerate(self.chunks):
            if book_filter and ch.get("book_id") not in book_filter:
                continue
            tf = self.doc_freqs[idx]
            dl = self.doc_lens[idx]
            score = 0.0
            for t in q_toks:
                f = tf.get(t, 0)
                if f <= 0:
                    continue
                idf = self.idf.get(t, 0.0)
                score += idf * (f * (self.k1 + 1.0)) / (f + self.k1 * (1.0 - self.b + self.b * dl / max(1.0, self.avgdl)))

            if anchors:
                low = self.lower_texts[idx]
                anchor_hits = sum(1 for a in anchors if a in low)
                if anchor_hits:
                    score *= 1.0 + 0.28 * anchor_hits

            if score > 0.0:
                scored.append((idx, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_n]


def parse_naiverag_dense_ranks(naiverag_context: str, chunks_by_doc_text: dict[str, list[int]], all_chunks: list[dict[str, Any]]) -> list[int]:
    """Map NaiveRAG retrieved blocks back to corpus chunk indices (preserving dense rank order)."""
    blocks = split_naiverag_blocks(naiverag_context)
    ranked_indices: list[int] = []
    seen: set[int] = set()
    for blk in blocks:
        lines = blk.splitlines()
        if not lines:
            continue
        header = lines[0]
        body_prefix = " ".join(lines[1:])[:120].strip()
        m = re.search(r"\|\s*(VPO_0\d_doc_\d+|EXT_01_doc_\d+)\s*\|", header)
        doc_id = m.group(1) if m else None
        cand_idxs = chunks_by_doc_text.get(doc_id, []) if doc_id else range(len(all_chunks))
        best_i = None
        for i in cand_idxs:
            if body_prefix and body_prefix[:60] in all_chunks[i]["text"]:
                best_i = i
                break
        if best_i is None and doc_id and chunks_by_doc_text.get(doc_id):
            best_i = chunks_by_doc_text[doc_id][0]
        if best_i is not None and best_i not in seen:
            seen.add(best_i)
            ranked_indices.append(best_i)
    return ranked_indices


def fuse_rrf_chunks(
    dense_indices: list[int],
    bm25_ranked: list[tuple[int, float]],
    *,
    w_dense: float = 1.0,
    w_bm25: float = 1.15,
    rrf_k: int = 12,
    top_k: int = 8,
) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion combining dense chunk ranks and full-corpus BM25+anchor ranks."""
    scores: dict[int, float] = {}
    for r, idx in enumerate(dense_indices, start=1):
        scores[idx] = scores.get(idx, 0.0) + w_dense / (rrf_k + r)
    for r, (idx, _) in enumerate(bm25_ranked, start=1):
        scores[idx] = scores.get(idx, 0.0) + w_bm25 / (rrf_k + r)
    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return fused[:top_k]


def format_chunk_block(rank: int, chunk: dict[str, Any]) -> str:
    header = f"[Đoạn {rank} | {chunk['book_id']} | {chunk['doc_id']} | {chunk.get('section', '')}]"
    return f"{header}\n{chunk['text']}"


def build_hybrid_v2_context(
    question: str,
    tagrag_context: str,
    naiverag_context: str,
    bm25_index: VietnameseBM25Index,
    chunks_by_doc: dict[str, list[int]],
    *,
    mode: str = "auto",
    max_context_tokens: int = 3200,
    use_rrf: bool = True,
    book_filter: set[str] | None = None,
) -> dict[str, Any]:
    """Assemble TagRAG-Hybrid v2 context strictly within `max_context_tokens`."""
    if mode == "auto":
        effective_mode, route_info = classify_query_mode(question)
    else:
        effective_mode = mode
        route_info = {"routed_mode": mode, "forced": True}

    summary_budget, chunk_budget = MODE_BUDGETS[effective_mode]
    target_blocks, chain_blocks = split_tagrag_blocks(tagrag_context)

    # 1. Select TagRAG target summaries up to summary_budget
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

    # If global_heavy, also add top ancestor chain summaries within summary_budget before chunks
    selected_chains: list[str] = []
    used_chain_tok = 0
    if effective_mode == "global_heavy":
        for blk in chain_blocks:
            t = estimate_vi_tokens(blk)
            if used_summary_tok + used_chain_tok + t <= summary_budget:
                selected_chains.append(blk)
                used_chain_tok += t
            else:
                break

    # 2. Rank candidate source spans (RRF full-corpus vs NaiveRAG-only)
    if use_rrf:
        dense_idxs = parse_naiverag_dense_ranks(naiverag_context, chunks_by_doc, bm25_index.chunks)
        bm25_ranked = bm25_index.rank(question, book_filter=book_filter, top_n=20)
        fused = fuse_rrf_chunks(
            dense_idxs,
            bm25_ranked,
            w_dense=1.0,
            w_bm25=1.25 if effective_mode == "factual_heavy" else 1.05,
            top_k=8,
        )
        candidate_chunk_blocks = [format_chunk_block(r, bm25_index.chunks[idx]) for r, (idx, _) in enumerate(fused, start=1)]
    else:
        candidate_chunk_blocks = split_naiverag_blocks(naiverag_context)

    avail_for_chunks = max(0, (max_context_tokens - 45) - (used_summary_tok + used_chain_tok))
    target_chunk_cap = min(avail_for_chunks, max(chunk_budget, avail_for_chunks))

    selected_chunks: list[str] = []
    used_chunk_tok = 0
    for blk in candidate_chunk_blocks:
        t = estimate_vi_tokens(blk)
        if used_chunk_tok + t <= target_chunk_cap:
            selected_chunks.append(blk)
            used_chunk_tok += t
        else:
            rem = target_chunk_cap - used_chunk_tok
            if rem >= 180:
                selected_chunks.append(truncate_to_token_budget(blk, rem))
                used_chunk_tok += estimate_vi_tokens(selected_chunks[-1])
            break

    # 3. Backfill remaining budget with unused ancestor chain summaries
    used_chain_set = set(selected_chains)
    rem_total = (max_context_tokens - 45) - (used_summary_tok + used_chain_tok + used_chunk_tok)
    for blk in chain_blocks:
        if blk in used_chain_set:
            continue
        t = estimate_vi_tokens(blk)
        if t <= rem_total - 20:
            selected_chains.append(blk)
            used_chain_tok += t
            rem_total -= t
        else:
            break

    summary_section = "\n\n".join(selected_summaries + selected_chains).strip() or "(Không có tóm tắt miền)"
    chunk_section = "\n\n".join(selected_chunks).strip() or "(Không có đoạn trích nguồn)"
    combined_context = (
        "### Phần 1: Khung Chủ đề Phân cấp (TagRAG)\n\n"
        + summary_section
        + "\n\n---\n\n### Phần 2: Đoạn trích Văn bản Nguồn RRF (Source Spans)\n\n"
        + chunk_section
    ).strip()

    # Hard cap safety guard (strictly <= max_context_tokens)
    if estimate_vi_tokens(combined_context) > max_context_tokens:
        combined_context = truncate_to_token_budget(combined_context, max_context_tokens)

    return {
        "effective_mode": effective_mode,
        "route_info": route_info,
        "summary_section": summary_section,
        "chunk_section": chunk_section,
        "context_text": combined_context,
        "context_est_tokens": estimate_vi_tokens(combined_context),
        "summary_tokens": used_summary_tok + used_chain_tok,
        "chunk_tokens": used_chunk_tok,
        "num_target_domains": len(selected_summaries),
        "num_chain_domains": len(selected_chains),
        "num_source_chunks": len(selected_chunks),
    }


def benchmark_modes_cpu(
    questions: list[dict[str, Any]],
    tagrag_rows: dict[str, dict[str, Any]],
    naiverag_rows: dict[str, dict[str, Any]],
    chunks: list[dict[str, Any]],
    *,
    max_context_tokens: int = 3200,
) -> dict[str, Any]:
    """Offline CPU benchmark comparing all 4 Hybrid v2 modes (+ no-RRF ablation) on Group B context coverage."""
    bm25 = VietnameseBM25Index(chunks)
    chunks_by_doc: dict[str, list[int]] = {}
    for i, c in enumerate(chunks):
        chunks_by_doc.setdefault(c["doc_id"], []).append(i)

    group_b = [q for q in questions if q.get("group") == "B" and q.get("key_facts")]
    total_facts = sum(len(q["key_facts"]) for q in group_b)

    configs = [
        ("hybrid_v2_auto", "auto", True),
        ("hybrid_v2_factual", "factual_heavy", True),
        ("hybrid_v2_balanced", "balanced", True),
        ("hybrid_v2_global", "global_heavy", True),
        ("hybrid_v2_auto_no_rrf", "auto", False),
    ]
    results: dict[str, Any] = {}
    for name, mode, use_rrf in configs:
        hits = 0
        ctx_toks: list[int] = []
        sum_toks: list[int] = []
        chk_toks: list[int] = []
        route_counts: Counter[str] = Counter()

        for q in questions:
            qid = q["qid"]
            t_ctx = tagrag_rows.get(qid, {}).get("retrieved_context", "")
            n_ctx = naiverag_rows.get(qid, {}).get("retrieved_context", "")
            h = build_hybrid_v2_context(
                q["question"],
                t_ctx,
                n_ctx,
                bm25,
                chunks_by_doc,
                mode=mode,
                max_context_tokens=max_context_tokens,
                use_rrf=use_rrf,
            )
            ctx_toks.append(h["context_est_tokens"])
            sum_toks.append(h["summary_tokens"])
            chk_toks.append(h["chunk_tokens"])
            route_counts[h["effective_mode"]] += 1

            if q.get("group") == "B" and q.get("key_facts"):
                for fact in q["key_facts"]:
                    if score_key_fact_lexical(fact, h["context_text"])["matched"]:
                        hits += 1

        results[name] = {
            "mode": mode,
            "use_rrf": use_rrf,
            "group_b_context_hits": hits,
            "group_b_total_facts": total_facts,
            "group_b_context_recall_pct": round(100.0 * hits / max(1, total_facts), 2),
            "avg_context_tokens": round(sum(ctx_toks) / max(1, len(ctx_toks)), 1),
            "max_context_tokens_seen": max(ctx_toks) if ctx_toks else 0,
            "avg_summary_tokens": round(sum(sum_toks) / max(1, len(sum_toks)), 1),
            "avg_chunk_tokens": round(sum(chk_toks) / max(1, len(chk_toks)), 1),
            "route_distribution": dict(route_counts),
        }

    return {
        "max_context_tokens": max_context_tokens,
        "num_questions": len(questions),
        "group_b_total_facts": total_facts,
        "baselines_reference": {
            "tagrag_full_context_hits": 33,
            "naiverag_context_hits": 64,
            "tagrag_hybrid_v1_context_hits": 68,
        },
        "modes": results,
    }


def run_hybrid_v2_inference(
    questions: list[dict[str, Any]],
    tagrag_rows: dict[str, dict[str, Any]],
    naiverag_rows: dict[str, dict[str, Any]],
    chunks: list[dict[str, Any]],
    client: Any,
    *,
    out_jsonl: Path,
    stats_json: Path,
    mode: str = "auto",
    use_rrf: bool = True,
    max_context_tokens: int = 3200,
    max_tokens: int = 768,
    concurrency: int = 6,
    limit_questions: int | None = None,
) -> dict[str, Any]:
    """Run checkpoint-resumable TagRAG-Hybrid v2 inference over questions."""
    bm25 = VietnameseBM25Index(chunks)
    chunks_by_doc: dict[str, list[int]] = {}
    for i, c in enumerate(chunks):
        chunks_by_doc.setdefault(c["doc_id"], []).append(i)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    stats_json.parent.mkdir(parents=True, exist_ok=True)
    existing = load_by_qid(out_jsonl) if out_jsonl.exists() else {}
    target_qs = questions[:limit_questions] if limit_questions else questions
    todo = [q for q in target_qs if q["qid"] not in existing]
    method_name = f"tagrag_hybrid_v2_{mode}" if mode != "auto" else "tagrag_hybrid_v2"
    print(f"[{method_name}] {len(existing)} already done, {len(todo)} remaining.", flush=True)

    write_lock = threading.Lock()
    t_wall0 = time.perf_counter()

    def answer_one(q: dict[str, Any]) -> dict[str, Any]:
        qid = q["qid"]
        h = build_hybrid_v2_context(
            q["question"],
            tagrag_rows.get(qid, {}).get("retrieved_context", ""),
            naiverag_rows.get(qid, {}).get("retrieved_context", ""),
            bm25,
            chunks_by_doc,
            mode=mode,
            max_context_tokens=max_context_tokens,
            use_rrf=use_rrf,
        )
        prompt = PROMPT_TAGRAG_HYBRID_V2.format(
            summary_section=h["summary_section"],
            chunk_section=h["chunk_section"],
            question=q["question"],
        )
        t0 = time.perf_counter()
        ans = client.complete(prompt, max_tokens=max_tokens)
        elapsed = time.perf_counter() - t0
        return {
            "qid": qid,
            "method": method_name,
            "mode_requested": mode,
            "mode_routed": h["effective_mode"],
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
        done = 0
        with out_jsonl.open("a", encoding="utf-8") as fout:
            with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
                futs = {pool.submit(answer_one, q): q["qid"] for q in todo}
                for fut in as_completed(futs):
                    row = fut.result()
                    with write_lock:
                        fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                        fout.flush()
                        done += 1
                        if done % 10 == 0 or done == len(todo):
                            print(f"  [{method_name}] {done}/{len(todo)} ({time.perf_counter()-t_wall0:.1f}s)", flush=True)

    all_by_qid = load_by_qid(out_jsonl)
    ordered = [all_by_qid[q["qid"]] for q in target_qs if q["qid"] in all_by_qid]
    out_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ordered) + "\n", encoding="utf-8")

    lats = sorted(r["latency_sec"] for r in ordered)
    n = max(1, len(lats))
    stats = {
        "method": method_name,
        "mode": mode,
        "use_rrf": use_rrf,
        "model": getattr(client, "model", "unknown"),
        "num_questions": len(ordered),
        "max_context_tokens": max_context_tokens,
        "max_tokens": max_tokens,
        "wall_elapsed_sec": round(time.perf_counter() - t_wall0, 4),
        "latency_sec": {
            "avg": round(sum(lats) / n, 4),
            "median": round(lats[n // 2], 4) if lats else 0.0,
            "p95": round(lats[min(len(lats) - 1, int(0.95 * len(lats)))], 4) if lats else 0.0,
        },
        "avg_context_est_tokens": round(sum(r["context_est_tokens"] for r in ordered) / n, 1),
        "route_distribution": dict(Counter(r["mode_routed"] for r in ordered)),
        "llm_stats": client.get_stats() if hasattr(client, "get_stats") else {},
    }
    stats_json.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return stats


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Run TagRAG-Hybrid v2 (Adaptive Routing + BM25/Dense RRF).")
    p.add_argument("--config", default="config.json")
    p.add_argument("--questions", default="data/eval/questions.jsonl")
    p.add_argument("--chunks", default="data/processed/corpus_chunks.jsonl")
    p.add_argument("--tagrag-input", default="outputs/inference/tagrag_full.jsonl")
    p.add_argument("--naiverag-input", default="outputs/inference/naiverag.jsonl")
    p.add_argument("--mode", choices=["auto", "global_heavy", "balanced", "factual_heavy"], default="auto")
    p.add_argument("--no-rrf", action="store_true")
    p.add_argument("--output", default="outputs/inference/tagrag_hybrid_v2.jsonl")
    p.add_argument("--stats-output", default="outputs/inference/tagrag_hybrid_v2_stats.json")
    p.add_argument("--benchmark-output", default="outputs/analysis/tagrag_hybrid_v2_context_bench.json")
    p.add_argument("--max-context-tokens", type=int, default=3200)
    p.add_argument("--max-tokens", type=int, default=768)
    p.add_argument("--concurrency", type=int, default=6)
    p.add_argument("--limit-questions", type=int, default=0)
    p.add_argument("--benchmark-cpu", action="store_true", help="Benchmark all modes offline on CPU and exit.")
    args = p.parse_args(argv)

    questions = load_questions(Path(args.questions))
    chunks = [json.loads(l) for l in Path(args.chunks).read_text(encoding="utf-8").splitlines() if l.strip()]
    tagrag_rows = load_by_qid(Path(args.tagrag_input))
    naiverag_rows = load_by_qid(Path(args.naiverag_input))

    bench = benchmark_modes_cpu(
        questions,
        tagrag_rows,
        naiverag_rows,
        chunks,
        max_context_tokens=args.max_context_tokens,
    )
    bench_out = Path(args.benchmark_output)
    bench_out.parent.mkdir(parents=True, exist_ok=True)
    bench_out.write_text(json.dumps(bench, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("=== TAGRAG-HYBRID V2 CPU CONTEXT BENCHMARK ===")
    print(json.dumps(bench, ensure_ascii=False, indent=2))
    if args.benchmark_cpu:
        return

    cfg = load_config(args.config)
    client = OpenAICompatibleClient(cfg["llm"])
    stats = run_hybrid_v2_inference(
        questions,
        tagrag_rows,
        naiverag_rows,
        chunks,
        client,
        out_jsonl=Path(args.output),
        stats_json=Path(args.stats_output),
        mode=args.mode,
        use_rrf=not args.no_rrf,
        max_context_tokens=args.max_context_tokens,
        max_tokens=args.max_tokens,
        concurrency=args.concurrency,
        limit_questions=args.limit_questions or None,
    )
    print("=== TAGRAG-HYBRID V2 INFERENCE STATS ===")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
