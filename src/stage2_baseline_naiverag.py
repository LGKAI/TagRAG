#!/usr/bin/env python3
"""NaiveRAG Baseline: Flat Chunk Dense Retrieval (BAAI/bge-m3 + nano-vectordb) + QA.

In --mock mode, performs pure-stdlib lexical TF cosine retrieval over corpus chunks
without importing numpy, torch, sentence-transformers, or nano-vectordb.
"""

from __future__ import annotations

import argparse
import array
import base64
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from llm_client import MockLLMClient, OpenAICompatibleClient, load_config  # noqa: E402
from prompts_vi import PROMPT_NAIVERAG_GENERATION  # noqa: E402
from stage2_tagrag_infer import (  # noqa: E402
    LazyBGEM3Embedder,
    est_tokens,
    summarize_latencies,
    tf_vector,
    truncate_text_to_tokens,
)


def decode_chunk_vdb(vdb_path: Path) -> tuple[list[dict[str, Any]], list[list[float]], int]:
    payload = json.loads(vdb_path.read_text(encoding="utf-8"))
    dim = int(payload["embedding_dim"])
    records = payload["data"]
    raw_bytes = base64.b64decode(payload["matrix"])
    arr = array.array("f")
    arr.frombytes(raw_bytes)
    if sys.byteorder == "big":
        arr.byteswap()
    if len(arr) != len(records) * dim:
        raise ValueError(f"Corrupt chunk VDB matrix in {vdb_path}")
    vecs = [list(arr[i * dim : (i + 1) * dim]) for i in range(len(records))]
    return records, vecs, dim


def assemble_chunk_context(
    ranked_chunks: list[tuple[dict[str, Any], float]],
    max_context_tokens: int,
) -> tuple[str, list[dict[str, Any]]]:
    blocks: list[str] = []
    used_meta: list[dict[str, Any]] = []
    used_tokens = 0
    used_chars = 0
    hard_char_cap = max_context_tokens * 3

    for rank, (chunk, score) in enumerate(ranked_chunks, start=1):
        header = f"[Đoạn {rank} | {chunk['book_id']} | {chunk['doc_id']} | {chunk.get('section', '')}]"
        block = f"{header}\n{chunk['text']}"
        btok = est_tokens(block)
        if rank == 1 and (btok > max_context_tokens or len(block) > hard_char_cap):
            block = truncate_text_to_tokens(block, max_context_tokens)
            btok = est_tokens(block)
        elif rank > 1 and (used_tokens + btok > max_context_tokens or used_chars + len(block) + 2 > hard_char_cap):
            break
        blocks.append(block)
        used_meta.append(
            {
                "chunk_id": chunk["chunk_id"],
                "doc_id": chunk["doc_id"],
                "book_id": chunk["book_id"],
                "score": round(float(score), 4),
            }
        )
        used_tokens += btok
        used_chars += len(block) + 2

    return "\n\n".join(blocks), used_meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NaiveRAG baseline.")
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--chunks-file", type=Path, default=None)
    parser.add_argument("--questions", type=Path, default=None)
    parser.add_argument("--index-dir", type=Path, default=None)
    parser.add_argument("--outputs-dir", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--max-context-tokens", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--rebuild-index", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    chunks_path = args.chunks_file or Path(cfg["paths"]["chunks_file"])
    questions_path = args.questions or Path(cfg["paths"]["questions_file"])
    index_dir = args.index_dir or (Path(cfg["paths"]["artifacts_dir"]) / "naive_rag")
    outputs_dir = args.outputs_dir or Path(cfg["paths"]["outputs_dir"]) / "inference"
    max_ctx_tok = args.max_context_tokens if args.max_context_tokens is not None else int(cfg["rag"].get("max_context_tokens", 4096))

    index_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    chunks = [json.loads(l) for l in chunks_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    questions = [json.loads(l) for l in questions_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit is not None:
        questions = questions[: args.limit]

    t_ret0 = time.perf_counter()
    index_elapsed_sec = 0.0
    per_q_retrieval: list[tuple[str, list[dict[str, Any]]]] = []
    embed_device = "mock_lexical"

    if args.mock:
        t_idx0 = time.perf_counter()
        chunk_vecs = [tf_vector(f"{c['book_title']} | {c.get('section', '')}\n{c['text']}") for c in chunks]
        index_elapsed_sec = round(time.perf_counter() - t_idx0, 4)

        for q in questions:
            q_tf, q_norm = tf_vector(q["question"])
            scored: list[tuple[float, int]] = []
            for ci, (c_tf, c_norm) in enumerate(chunk_vecs):
                if q_norm <= 1e-12 or c_norm <= 1e-12:
                    sim = 0.0
                else:
                    dot = sum(q_tf[t] * c_tf[t] for t in q_tf if t in c_tf)
                    sim = dot / (q_norm * c_norm)
                scored.append((sim, ci))
            scored.sort(key=lambda x: (-x[0], x[1]))
            top_pairs = [(chunks[ci], sim) for sim, ci in scored[: args.top_k]]
            per_q_retrieval.append(assemble_chunk_context(top_pairs, max_ctx_tok))
    else:
        import numpy as np  # type: ignore
        from nano_vectordb import NanoVectorDB  # type: ignore

        vdb_path = index_dir / "vdb_chunks.json"
        embedder = LazyBGEM3Embedder(cfg["embedding"])
        try:
            if args.rebuild_index or not vdb_path.exists():
                t_idx0 = time.perf_counter()
                chunk_texts = [f"{c['book_title']} | {c.get('section', '')}\n{c['text']}" for c in chunks]
                print(f"[naiverag] Encoding {len(chunk_texts)} chunks with {cfg['embedding']['model']}...", flush=True)
                c_vecs = embedder.encode(chunk_texts)
                dim = int(c_vecs.shape[1])
                vdb = NanoVectorDB(dim, storage_file=str(vdb_path))
                records = [
                    {
                        "__id__": c["chunk_id"],
                        "__vector__": np.asarray(c_vecs[i], dtype=np.float32),
                        "chunk_id": c["chunk_id"],
                        "doc_id": c["doc_id"],
                        "book_id": c["book_id"],
                        "book_title": c["book_title"],
                        "section": c.get("section", ""),
                        "text": c["text"],
                    }
                    for i, c in enumerate(chunks)
                ]
                vdb.upsert(records)
                vdb.save()
                index_elapsed_sec = round(time.perf_counter() - t_idx0, 4)
                print(f"[naiverag] Indexed {len(chunks)} chunks into {vdb_path} in {index_elapsed_sec}s", flush=True)

            q_vecs = embedder.encode([q["question"] for q in questions])
            embed_device = embedder.used_device
        finally:
            embedder.close()

        chunk_records, chunk_vecs_list, _ = decode_chunk_vdb(vdb_path)
        chunk_mat = np.asarray(chunk_vecs_list, dtype=np.float32)
        scores_mat = q_vecs @ chunk_mat.T
        for qi in range(len(questions)):
            row_scores = scores_mat[qi]
            top_idx = np.argsort(-row_scores)[: args.top_k]
            top_pairs = [(chunk_records[int(j)], float(row_scores[int(j)])) for j in top_idx]
            per_q_retrieval.append(assemble_chunk_context(top_pairs, max_ctx_tok))

    retrieval_elapsed_sec = round(time.perf_counter() - t_ret0, 4)

    client: Any = MockLLMClient() if args.mock else OpenAICompatibleClient(cfg["llm"])
    client.reset_stats()
    workers = 1 if args.mock else max(1, min(getattr(client, "concurrency", 8), len(questions)))
    prompts = [
        PROMPT_NAIVERAG_GENERATION.format(question=q["question"], context_data=ctx)
        for q, (ctx, _) in zip(questions, per_q_retrieval)
    ]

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
            ctx, used_chunks = per_q_retrieval[i]
            results[i] = {
                "qid": questions[i]["qid"],
                "method": "naiverag",
                "answer": ans,
                "retrieved_context": ctx,
                "retrieved_chunks": used_chunks,
                "latency_sec": dt,
                "llm_calls": 1,
                "context_est_tokens": est_tokens(ctx),
            }
            done += 1
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_infer_one, idx) for idx in range(len(questions))]
            for fut in as_completed(futs):
                i, ans, dt = fut.result()
                ctx, used_chunks = per_q_retrieval[i]
                results[i] = {
                    "qid": questions[i]["qid"],
                    "method": "naiverag",
                    "answer": ans,
                    "retrieved_context": ctx,
                    "retrieved_chunks": used_chunks,
                    "latency_sec": dt,
                    "llm_calls": 1,
                    "context_est_tokens": est_tokens(ctx),
                }
                done += 1
                if done % 20 == 0 or done == len(questions):
                    print(f"[naiverag] {done}/{len(questions)} done", flush=True)

    query_elapsed_sec = round(time.perf_counter() - t_wall0, 4)
    rows = [r for r in results if r is not None]
    (outputs_dir / "naiverag.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )

    stats = {
        "method": "naiverag",
        "model": "MockLLMClient" if args.mock else cfg["llm"]["model"],
        "num_chunks_indexed": len(chunks),
        "num_questions": len(rows),
        "top_k": args.top_k,
        "max_context_tokens": max_ctx_tok,
        "max_tokens": args.max_tokens,
        "index_elapsed_sec": index_elapsed_sec,
        "retrieval_total_elapsed_sec": retrieval_elapsed_sec,
        "query_elapsed_sec": query_elapsed_sec,
        "embedding_device": embed_device,
        "latency_sec": summarize_latencies([r["latency_sec"] for r in rows]),
        "avg_context_est_tokens": round(sum(r["context_est_tokens"] for r in rows) / max(1, len(rows)), 1),
        "llm_stats": client.get_stats(),
    }
    (outputs_dir / "naiverag_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[naiverag] Saved {len(rows)} answers and naiverag_stats.json to {outputs_dir}", flush=True)


if __name__ == "__main__":
    main()
