#!/usr/bin/env python3
"""LightRAG Baseline (lightrag-hku hybrid KG+Vector RAG) powered by shared Qwen3-4B & BGE-M3.

Supports modern async lightrag-hku API (`initialize_storages`, `initialize_pipeline_status`,
`finalize_storages`) on Kaggle, plus zero-dependency --mock mode locally.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import inspect
import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from llm_client import MockLLMClient, OpenAICompatibleClient, load_config  # noqa: E402
from prompts_vi import PROMPT_NAIVERAG_GENERATION  # noqa: E402
from stage2_tagrag_infer import LazyBGEM3Embedder, est_tokens, summarize_latencies, tf_vector  # noqa: E402


def parse_graphml_counts(graphml_path: Path) -> dict[str, int]:
    """Count nodes and edges in LightRAG's GraphML file using pure stdlib XML parser."""
    if not graphml_path.exists():
        return {"num_entities": 0, "num_relations": 0}
    tree = ET.parse(graphml_path)
    root = tree.getroot()
    nodes = 0
    edges = 0
    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        if tag == "node":
            nodes += 1
        elif tag == "edge":
            edges += 1
    return {"num_entities": nodes, "num_relations": edges}


def prepare_resume_workdir(work_dir: Path) -> set[str]:
    """Clean stale locks and incomplete docs before LightRAG initialization."""
    for lock_file in work_dir.glob("*.lock"):
        try:
            lock_file.unlink()
        except OSError:
            pass

    ds_path = work_dir / "kv_store_doc_status.json"
    if not ds_path.exists():
        return set()

    ds = json.loads(ds_path.read_text(encoding="utf-8"))
    processed_hashes = {
        v["content_hash"]
        for v in ds.values()
        if v.get("status") == "processed" and v.get("content_hash")
    }
    incomplete_ids = [k for k, v in ds.items() if v.get("status") != "processed"]

    if incomplete_ids:
        drop_chunk_ids: set[str] = set()
        for k in incomplete_ids:
            drop_chunk_ids.update(ds[k].get("chunks_list", []))
            ds.pop(k, None)
        ds_path.write_text(json.dumps(ds, ensure_ascii=False, indent=2), encoding="utf-8")

        fd_path = work_dir / "kv_store_full_docs.json"
        if fd_path.exists():
            fd = json.loads(fd_path.read_text(encoding="utf-8"))
            for k in incomplete_ids:
                fd.pop(k, None)
            fd_path.write_text(json.dumps(fd, ensure_ascii=False, indent=2), encoding="utf-8")

        tc_path = work_dir / "kv_store_text_chunks.json"
        if tc_path.exists() and drop_chunk_ids:
            tc = json.loads(tc_path.read_text(encoding="utf-8"))
            for cid in drop_chunk_ids:
                tc.pop(cid, None)
            tc_path.write_text(json.dumps(tc, ensure_ascii=False, indent=2), encoding="utf-8")

        print(
            f"[LightRAG resume] Cleaned {len(incomplete_ids)} incomplete doc(s) and "
            f"{len(drop_chunk_ids)} partial chunk(s); {len(processed_hashes)} docs already processed.",
            flush=True,
        )

    return processed_hashes


async def run_real_lightrag(
    args: argparse.Namespace,
    cfg: dict[str, Any],
    chunks: list[dict[str, Any]],
    questions: list[dict[str, Any]],
    work_dir: Path,
    outputs_dir: Path,
) -> None:
    import numpy as np  # type: ignore
    from lightrag import LightRAG, QueryParam  # type: ignore
    from lightrag.kg.shared_storage import initialize_pipeline_status  # type: ignore

    try:
        from lightrag import EmbeddingFunc  # type: ignore
    except ImportError:
        from lightrag.utils import EmbeddingFunc  # type: ignore

    client = OpenAICompatibleClient(cfg["llm"])
    embedder = LazyBGEM3Embedder(cfg["embedding"])
    embedder.warmup()
    phase_state = {"max_tokens": max(1536, int(cfg["llm"].get("max_tokens", 1024)))}

    async def llm_model_func(
        prompt: str,
        system_prompt: str | None = None,
        history_messages: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> str:
        # Filter LightRAG internal kwargs cleanly before forwarding to OpenAICompatibleClient
        full_prompt = prompt
        if history_messages:
            hist_lines = []
            for msg in history_messages:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                if content:
                    hist_lines.append(f"[{role}]: {content}")
            if hist_lines:
                full_prompt = "\n".join(hist_lines) + "\n\n" + prompt

        req_max_tokens = min(int(kwargs.get("max_tokens") or phase_state["max_tokens"]), 1536)
        req_temp = kwargs.get("temperature")

        # Defensive hard cap so system_prompt + full_prompt fits inside vLLM max-model-len=6144
        max_input_chars = 13500
        sys_txt = system_prompt or ""
        if len(sys_txt) + len(full_prompt) > max_input_chars:
            if len(sys_txt) > 10500:
                sys_txt = sys_txt[:10500] + "\n...[ngữ cảnh được rút gọn để vừa giới hạn ngữ cảnh mô hình]..."
            rem = max(1500, max_input_chars - len(sys_txt))
            if len(full_prompt) > rem:
                full_prompt = full_prompt[:rem] + "\n...[truncated]"
            system_prompt = sys_txt if system_prompt is not None else None

        return await asyncio.to_thread(
            client.complete,
            full_prompt,
            system_prompt=system_prompt,
            temperature=req_temp,
            max_tokens=req_max_tokens,
        )

    async def embed_async(texts: list[str]):
        vecs = await asyncio.to_thread(embedder.encode, list(texts))
        return np.asarray(vecs, dtype=np.float32)

    processed_hashes = prepare_resume_workdir(work_dir)

    emb_dim = int(cfg["embedding"].get("dim", 1024))
    rag_params = set(inspect.signature(LightRAG.__init__).parameters.keys())
    rag_kwargs: dict[str, Any] = {
        "working_dir": str(work_dir),
        "llm_model_func": llm_model_func,
        "llm_model_name": cfg["llm"]["model"],
        "llm_model_max_async": max(1, getattr(client, "concurrency", 8)),
        "max_parallel_insert": max(1, args.max_parallel_insert),
        "embedding_func": EmbeddingFunc(
            embedding_dim=emb_dim,
            max_token_size=8192,
            func=embed_async,
        ),
        "embedding_func_max_async": 1,
        "chunk_token_size": 2048,
        "chunk_overlap_token_size": 0,
    }
    rag = LightRAG(**{k: v for k, v in rag_kwargs.items() if k in rag_params})

    await rag.initialize_storages()
    await initialize_pipeline_status()

    index_elapsed_sec = 0.0
    index_llm_stats: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []

    try:
        if not args.skip_index:
            client.reset_stats()
            t_idx0 = time.perf_counter()
            docs = [
                f"[{c['book_title']} | {c['doc_id']} | {c.get('section', '')}]\n{c['text']}"
                for c in chunks
            ]
            remaining_docs = [
                d
                for d in docs
                if hashlib.md5(d.strip().encode("utf-8")).hexdigest() not in processed_hashes
                and hashlib.md5(d.encode("utf-8")).hexdigest() not in processed_hashes
            ]
            print(
                f"[LightRAG index] Total chunks={len(docs)} | already_processed={len(docs) - len(remaining_docs)} "
                f"| remaining={len(remaining_docs)} | max_parallel_insert={args.max_parallel_insert}",
                flush=True,
            )
            bs = max(1, args.batch_size)
            total_batches = (len(remaining_docs) + bs - 1) // bs
            for bi in range(total_batches):
                batch = remaining_docs[bi * bs : (bi + 1) * bs]
                ds_path = work_dir / "kv_store_doc_status.json"
                failed_before = 0
                if bi == 0 and ds_path.exists():
                    ds_pre = json.loads(ds_path.read_text(encoding="utf-8"))
                    failed_before = sum(1 for v in ds_pre.values() if v.get("status") == "failed")

                tb = time.perf_counter()
                await rag.ainsert(batch)
                st_now = client.get_stats()
                print(
                    f"[LightRAG index] batch {bi + 1}/{total_batches} ({len(batch)} chunks) "
                    f"done in {time.perf_counter() - tb:.1f}s | calls={st_now['total_calls']}",
                    flush=True,
                )
                if bi == 0 and ds_path.exists():
                    ds_post = json.loads(ds_path.read_text(encoding="utf-8"))
                    failed_post = [v for v in ds_post.values() if v.get("status") == "failed"]
                    new_failed = len(failed_post) - failed_before
                    if new_failed >= len(batch):
                        sample_errs = [v.get("error_msg", "") for v in failed_post[-2:]]
                        raise RuntimeError(
                            f"LightRAG batch 1 failed for all {new_failed}/{len(batch)} docs: {sample_errs}"
                        )
            session_index_elapsed_sec = round(time.perf_counter() - t_idx0, 4)
            index_elapsed_sec = round(args.prior_index_elapsed_sec + session_index_elapsed_sec, 4)
            session_llm = client.get_stats()
            index_llm_stats = dict(session_llm)
            index_llm_stats["total_calls"] = session_llm.get("total_calls", 0) + args.prior_index_llm_calls
            index_llm_stats["session_total_calls"] = session_llm.get("total_calls", 0)
            index_llm_stats["prior_total_calls"] = args.prior_index_llm_calls
            index_llm_stats["session_elapsed_sec"] = session_index_elapsed_sec
            index_llm_stats["prior_elapsed_sec"] = args.prior_index_elapsed_sec

        graph_stats = parse_graphml_counts(work_dir / "graph_chunk_entity_relation.graphml")
        print(f"[LightRAG] Graph stats: {graph_stats}", flush=True)

        # Query phase
        client.reset_stats()
        phase_state["max_tokens"] = args.max_tokens
        qp_params = set(inspect.signature(QueryParam).parameters.keys())

        def make_qp(**kw: Any) -> Any:
            filtered = {k: v for k, v in kw.items() if k in qp_params}
            return QueryParam(**filtered)

        t_q0 = time.perf_counter()
        for qi, q in enumerate(questions, start=1):
            calls_before = client.get_stats()["total_calls"]
            t0 = time.perf_counter()

            ctx_text = ""
            if "only_need_context" in qp_params:
                try:
                    ctx_raw = await rag.aquery(
                        q["question"],
                        param=make_qp(
                            mode=args.query_mode,
                            only_need_context=True,
                            max_total_tokens=3200,
                            max_entity_tokens=1000,
                            max_relation_tokens=1000,
                            top_k=15,
                            chunk_top_k=4,
                        ),
                    )
                    if isinstance(ctx_raw, str):
                        ctx_text = ctx_raw
                except Exception:
                    ctx_text = ""

            ans_raw = await rag.aquery(
                q["question"],
                param=make_qp(
                    mode=args.query_mode,
                    max_total_tokens=3200,
                    max_entity_tokens=1000,
                    max_relation_tokens=1000,
                    top_k=15,
                    chunk_top_k=4,
                    user_prompt="Hãy trả lời toàn diện bằng tiếng Việt, có cấu trúc mục Markdown rõ ràng và dẫn chứng cụ thể từ tài liệu.",
                ),
            )
            answer = ans_raw if isinstance(ans_raw, str) else str(ans_raw)
            dt = round(time.perf_counter() - t0, 4)
            calls_after = client.get_stats()["total_calls"]

            rows.append(
                {
                    "qid": q["qid"],
                    "method": "lightrag",
                    "answer": answer,
                    "retrieved_context": ctx_text,
                    "latency_sec": dt,
                    "llm_calls": max(1, calls_after - calls_before),
                    "context_est_tokens": est_tokens(ctx_text),
                    "query_mode": args.query_mode,
                }
            )
            if qi % 10 == 0 or qi == len(questions):
                print(f"[LightRAG query] {qi}/{len(questions)} done", flush=True)

        query_elapsed_sec = round(time.perf_counter() - t_q0, 4)
        query_llm_stats = client.get_stats()
    finally:
        await rag.finalize_storages()
        embedder.close()

    (outputs_dir / "lightrag.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )

    stats = {
        "method": "lightrag",
        "model": cfg["llm"]["model"],
        "query_mode": args.query_mode,
        "num_chunks_indexed": len(chunks),
        "num_questions": len(rows),
        "max_tokens": args.max_tokens,
        "index_elapsed_sec": index_elapsed_sec,
        "index_llm_stats": index_llm_stats,
        "graph_stats": graph_stats,
        "query_elapsed_sec": query_elapsed_sec,
        "latency_sec": summarize_latencies([r["latency_sec"] for r in rows]),
        "avg_context_est_tokens": round(sum(r["context_est_tokens"] for r in rows) / max(1, len(rows)), 1),
        "llm_stats": query_llm_stats,
    }
    (outputs_dir / "lightrag_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[lightrag] Saved {len(rows)} answers and lightrag_stats.json to {outputs_dir}", flush=True)


def run_mock_lightrag(
    args: argparse.Namespace,
    chunks: list[dict[str, Any]],
    questions: list[dict[str, Any]],
    work_dir: Path,
    outputs_dir: Path,
) -> None:
    """Pure-stdlib offline simulation matching real LightRAG outputs and schema."""
    client = MockLLMClient()

    t_idx0 = time.perf_counter()
    chunk_vecs = [tf_vector(f"{c['book_title']} | {c.get('section', '')}\n{c['text']}") for c in chunks]
    # Write a tiny placeholder graphml marker inside work_dir in mock mode
    (work_dir / "graph_chunk_entity_relation.graphml").write_text(
        '<graphml xmlns="http://graphml.graphdrawing.org/xmlns">'
        '<graph edgedefault="undirected">'
        '<node id="MOCK_E1"/><node id="MOCK_E2"/><edge source="MOCK_E1" target="MOCK_E2"/>'
        "</graph></graphml>",
        encoding="utf-8",
    )
    index_elapsed_sec = round(time.perf_counter() - t_idx0, 4)
    index_llm_stats = {"total_calls": len(chunks), "failed_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_latency_sec": 0.0}
    graph_stats = parse_graphml_counts(work_dir / "graph_chunk_entity_relation.graphml")

    client.reset_stats()
    rows: list[dict[str, Any]] = []
    t_q0 = time.perf_counter()
    for q in questions:
        t0 = time.perf_counter()
        q_tf, q_norm = tf_vector(q["question"])
        scored = []
        for ci, (c_tf, c_norm) in enumerate(chunk_vecs):
            sim = sum(q_tf[t] * c_tf[t] for t in q_tf if t in c_tf) / (q_norm * c_norm) if (q_norm > 1e-12 and c_norm > 1e-12) else 0.0
            scored.append((sim, ci))
        scored.sort(key=lambda x: (-x[0], x[1]))
        ctx = "\n\n".join(
            f"[LightRAG-Mock | {chunks[ci]['chunk_id']}]\n{chunks[ci]['text']}"
            for _, ci in scored[:4]
        )
        ans = client.complete(PROMPT_NAIVERAG_GENERATION.format(question=q["question"], context_data=ctx), max_tokens=args.max_tokens)
        rows.append(
            {
                "qid": q["qid"],
                "method": "lightrag",
                "answer": ans,
                "retrieved_context": ctx,
                "latency_sec": round(time.perf_counter() - t0, 4),
                "llm_calls": 1,
                "context_est_tokens": est_tokens(ctx),
                "query_mode": args.query_mode,
            }
        )

    query_elapsed_sec = round(time.perf_counter() - t_q0, 4)
    (outputs_dir / "lightrag.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    stats = {
        "method": "lightrag",
        "model": "MockLLMClient",
        "query_mode": args.query_mode,
        "num_chunks_indexed": len(chunks),
        "num_questions": len(rows),
        "max_tokens": args.max_tokens,
        "index_elapsed_sec": index_elapsed_sec,
        "index_llm_stats": index_llm_stats,
        "graph_stats": graph_stats,
        "query_elapsed_sec": query_elapsed_sec,
        "latency_sec": summarize_latencies([r["latency_sec"] for r in rows]),
        "avg_context_est_tokens": round(sum(r["context_est_tokens"] for r in rows) / max(1, len(rows)), 1),
        "llm_stats": client.get_stats(),
    }
    (outputs_dir / "lightrag_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[lightrag --mock] Saved {len(rows)} answers and lightrag_stats.json to {outputs_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LightRAG baseline.")
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--chunks-file", type=Path, default=None)
    parser.add_argument("--questions", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--outputs-dir", type=Path, default=None)
    parser.add_argument("--query-mode", choices=["hybrid", "local", "global", "naive"], default="hybrid")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-parallel-insert", type=int, default=4)
    parser.add_argument("--prior-index-elapsed-sec", type=float, default=0.0)
    parser.add_argument("--prior-index-llm-calls", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--skip-index", action="store_true")
    parser.add_argument("--limit-chunks", type=int, default=None)
    parser.add_argument("--limit-questions", type=int, default=None)
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    chunks_path = args.chunks_file or Path(cfg["paths"]["chunks_file"])
    questions_path = args.questions or Path(cfg["paths"]["questions_file"])
    work_dir = args.work_dir or (Path(cfg["paths"]["artifacts_dir"]) / "lightrag")
    outputs_dir = args.outputs_dir or Path(cfg["paths"]["outputs_dir"]) / "inference"

    work_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    chunks = [json.loads(l) for l in chunks_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit_chunks is not None:
        chunks = chunks[: args.limit_chunks]

    questions = [json.loads(l) for l in questions_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit_questions is not None:
        questions = questions[: args.limit_questions]

    if args.mock:
        run_mock_lightrag(args, chunks, questions, work_dir, outputs_dir)
    else:
        asyncio.run(run_real_lightrag(args, cfg, chunks, questions, work_dir, outputs_dir))


if __name__ == "__main__":
    main()
