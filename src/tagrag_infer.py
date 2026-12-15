#!/usr/bin/env python3
"""TagRAG Stage 2 Inference & Ablations (full, w/o chain, w/o fusion, incremental v1/v2).

Supports both GPU/vLLM real execution (BAAI/bge-m3 FP16 + OpenAICompatibleClient)
and zero-dependency offline --mock execution using pure stdlib lexical TF retrieval.
"""

from __future__ import annotations

import argparse
import array
import base64
import json
import math
import re
import statistics
import sys
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from openai_llm_client import MockLLMClient, OpenAICompatibleClient, load_config  # noqa: E402
from prompts_vi import PROMPT_TAG_GENERATION  # noqa: E402


# ---------------------------------------------------------------------------
# Token Estimation & Pure-Stdlib Helpers
# ---------------------------------------------------------------------------

def est_tokens(text: str) -> int:
    return int(len(text.split()) * 2.0)


def truncate_text_to_tokens(text: str, max_tokens: int) -> str:
    max_words = max(16, int(max_tokens / 2.0))
    words = text.split()
    if len(words) <= max_words:
        result = text
    else:
        result = " ".join(words[:max_words]) + " ..."
    hard_char_cap = max_tokens * 3
    if len(result) > hard_char_cap:
        result = result[:hard_char_cap].rsplit(" ", 1)[0] + " ..."
    return result


def tokenize_vi(text: str) -> list[str]:
    return re.findall(r"[0-9A-Za-zÀ-ỹ]+", text.lower())


def tf_vector(text: str) -> tuple[dict[str, float], float]:
    counts = Counter(tokenize_vi(text))
    if not counts:
        return {}, 0.0
    norm = math.sqrt(sum(v * v for v in counts.values()))
    return {k: float(v) for k, v in counts.items()}, norm


def lexical_top_k(
    query: str,
    domain_names: list[str],
    domain_texts: list[str],
    top_k: int,
) -> list[tuple[str, float]]:
    q_vec, q_norm = tf_vector(query)
    if q_norm <= 1e-12:
        return [(dn, 0.0) for dn in domain_names[:top_k]]
    scored: list[tuple[float, str]] = []
    for dn, dtext in zip(domain_names, domain_texts):
        d_vec, d_norm = tf_vector(dtext)
        if d_norm <= 1e-12:
            sim = 0.0
        else:
            dot = sum(q_vec[t] * d_vec[t] for t in q_vec if t in d_vec)
            sim = dot / (q_norm * d_norm)
        scored.append((sim, dn))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [(dn, round(sim, 4)) for sim, dn in scored[:top_k]]


def decode_vdb_domains(vdb_path: Path) -> tuple[list[str], list[list[float]], int]:
    """Decode vdb_domains.json matrix using stdlib only (convertible to numpy when available)."""
    payload = json.loads(vdb_path.read_text(encoding="utf-8"))
    dim = int(payload["embedding_dim"])
    records = payload["data"]
    raw_bytes = base64.b64decode(payload["matrix"])
    arr = array.array("f")
    arr.frombytes(raw_bytes)
    if sys.byteorder == "big":
        arr.byteswap()
    if len(arr) != len(records) * dim:
        raise ValueError(f"Corrupt VDB matrix in {vdb_path}: {len(arr)} floats vs {len(records)}*{dim}")
    names: list[str] = []
    vecs: list[list[float]] = []
    for i, rec in enumerate(records):
        names.append(rec.get("domain_name") or rec.get("__id__"))
        vecs.append(list(arr[i * dim : (i + 1) * dim]))
    return names, vecs, dim


# ---------------------------------------------------------------------------
# Artifact Loading & Raw Un-Fused Domain Descriptions
# ---------------------------------------------------------------------------

def build_raw_domain_text(domain_name: str, graph: dict[str, Any]) -> str:
    """Assemble un-fused raw domain descriptions + up to 5 linked object descriptions."""
    vd = graph["Vd"]
    vo = graph["Vo"]
    dom_to_objs = graph.get("domain_to_objects", {})
    eod = graph.get("Eod", {})

    d_info = vd.get(domain_name, {})
    descs = [str(d).strip() for d in d_info.get("descriptions", []) if str(d).strip()]
    parts: list[str] = []
    if descs:
        parts.append(" ".join(descs))
    else:
        parts.append(domain_name)

    linked_objs = dom_to_objs.get(domain_name, [])[:5]
    if linked_objs:
        obj_lines: list[str] = []
        for obj_name in linked_objs:
            o_info = vo.get(obj_name, {})
            o_type = o_info.get("type", "THỰC THỂ")
            o_desc = " ".join(str(x).strip() for x in o_info.get("descriptions", [])[:2] if str(x).strip())
            rel_descs = eod.get(obj_name, {}).get("rel_descriptions", [])
            rel_txt = f" ({rel_descs[0]})" if rel_descs else ""
            if o_desc:
                obj_lines.append(f"- {obj_name} [{o_type}]: {o_desc}{rel_txt}")
            else:
                obj_lines.append(f"- {obj_name} [{o_type}]{rel_txt}")
        if obj_lines:
            parts.append("Thực thể liên kết:\n" + "\n".join(obj_lines))

    return "\n".join(parts)


def load_snapshot(artifacts_dir: Path, version: str) -> dict[str, Any]:
    snap_dir = artifacts_dir / f"tagrag_{version}"
    if not snap_dir.exists():
        raise FileNotFoundError(f"Missing TagRAG snapshot directory: {snap_dir}")
    graph = json.loads((snap_dir / "graph.json").read_text(encoding="utf-8"))
    summaries = json.loads((snap_dir / "domain_summaries.json").read_text(encoding="utf-8"))
    return {
        "version": version,
        "dir": snap_dir,
        "graph": graph,
        "summaries": summaries,
    }


# ---------------------------------------------------------------------------
# Hierarchical Chain Context Builder
# ---------------------------------------------------------------------------

def build_context(
    top_domains: list[tuple[str, float]],
    graph: dict[str, Any],
    text_lookup: dict[str, str],
    use_chain: bool,
    max_context_tokens: int,
) -> tuple[str, list[str]]:
    """Build hierarchical TagRAG context within max_context_tokens budget."""
    vd = graph["Vd"]
    ed_parents = graph.get("Ed_parents", {})
    ed_children = graph.get("Ed_children", {})

    blocks: list[str] = []
    included_domains: list[str] = []
    seen: set[str] = set()
    used_tokens = 0
    hard_char_cap = max_context_tokens * 3
    used_chars = 0

    def try_append(dn: str, role_label: str, force_first: bool = False) -> bool:
        nonlocal used_tokens, used_chars
        if dn in seen or dn not in vd:
            return False
        lvl = int(vd[dn]["level"])
        body = text_lookup.get(dn, "").strip() or dn
        block = f"[L{lvl} | {role_label}] {dn}\n{body}"
        btok = est_tokens(block)
        if not force_first:
            if used_tokens + btok > max_context_tokens or used_chars + len(block) + 2 > hard_char_cap:
                return False
        else:
            if btok > max_context_tokens or len(block) > hard_char_cap:
                block = truncate_text_to_tokens(block, max_context_tokens)
                btok = est_tokens(block)
        seen.add(dn)
        blocks.append(block)
        included_domains.append(dn)
        used_tokens += btok
        used_chars += len(block) + 2
        return True

    # 1. Target domains (always prioritize top-k matches)
    for idx, (dn, _score) in enumerate(top_domains):
        try_append(dn, "Mục tiêu", force_first=(idx == 0 and not blocks))

    if use_chain:
        # 2. BFS upward ancestors (closest parents first up to root)
        queue: deque[str] = deque([dn for dn, _ in top_domains if dn in vd])
        visited_bfs: set[str] = set(queue)
        ancestors: list[str] = []
        while queue:
            cur = queue.popleft()
            for p in ed_parents.get(cur, []):
                if p not in visited_bfs and p in vd:
                    visited_bfs.add(p)
                    ancestors.append(p)
                    queue.append(p)

        for anc in ancestors:
            if not try_append(anc, "Chuỗi cha"):
                break

        # 3. Direct children (up to 2 per target) if token budget permits
        for dn, _ in top_domains:
            added_ch = 0
            for ch in ed_children.get(dn, []):
                if added_ch >= 2:
                    break
                if ch in seen:
                    continue
                if try_append(ch, "Nhánh con"):
                    added_ch += 1

    return "\n\n".join(blocks), included_domains


# ---------------------------------------------------------------------------
# Lazy BGE-M3 Embedder Wrapper (Real Mode Only)
# ---------------------------------------------------------------------------

class LazyBGEM3Embedder:
    """Thread-safe BAAI/bge-m3 FP32 loader on cuda:1 (with CPU OOM fallback) and max_seq_length=768."""

    def __init__(self, emb_cfg: dict[str, Any]) -> None:
        self.emb_cfg = emb_cfg
        self._lock = threading.Lock()
        self._model = None
        self.used_device = "cpu"

    def _ensure_loaded_locked(self) -> None:
        if self._model is not None:
            return
        import torch  # type: ignore
        from sentence_transformers import SentenceTransformer  # type: ignore

        req_dev = self.emb_cfg.get("device", "cuda:1")
        if req_dev.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        elif req_dev.startswith("cuda:") and torch.cuda.device_count() <= int(req_dev.split(":")[1]):
            device = "cuda:0"
        else:
            device = req_dev

        def _load_fp32(target_dev: str):
            m = SentenceTransformer(self.emb_cfg["model"], device=target_dev)
            m.max_seq_length = 768
            return m

        try:
            self._model = _load_fp32(device)
            self.used_device = device
        except RuntimeError as exc:
            if device.startswith("cuda"):
                print(f"[WARN] BGE-M3 load on {device} failed ({exc}); falling back to CPU...", flush=True)
                self._model = _load_fp32("cpu")
                self.used_device = "cpu"
            else:
                raise

    def warmup(self) -> None:
        with self._lock:
            self._ensure_loaded_locked()

    def encode(self, texts: list[str]):
        import numpy as np  # type: ignore
        import torch  # type: ignore

        with self._lock:
            self._ensure_loaded_locked()
            if self.used_device.startswith("cuda"):
                batch_size = min(int(self.emb_cfg.get("batch_size", 16)), 12)
            else:
                batch_size = min(int(self.emb_cfg.get("batch_size", 32)), 32)
            try:
                with torch.inference_mode():
                    vecs = self._model.encode(
                        texts,
                        batch_size=batch_size,
                        normalize_embeddings=True,
                        show_progress_bar=False,
                    )
            except RuntimeError as exc:
                if self.used_device.startswith("cuda"):
                    print(f"[WARN] BGE-M3 encode on {self.used_device} failed ({exc}); switching to CPU...", flush=True)
                    del self._model
                    self._model = None
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    from sentence_transformers import SentenceTransformer  # type: ignore
                    self._model = SentenceTransformer(self.emb_cfg["model"], device="cpu")
                    self._model.max_seq_length = 768
                    self.used_device = "cpu"
                    with torch.inference_mode():
                        vecs = self._model.encode(
                            texts,
                            batch_size=32,
                            normalize_embeddings=True,
                            show_progress_bar=False,
                        )
                else:
                    raise
            return np.asarray(vecs, dtype=np.float32)

    def close(self) -> None:
        with self._lock:
            if self._model is not None:
                del self._model
                self._model = None
                import torch  # type: ignore
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Concurrent Variant Execution & Stats
# ---------------------------------------------------------------------------

def summarize_latencies(latencies: list[float]) -> dict[str, float]:
    if not latencies:
        return {"avg": 0.0, "median": 0.0, "p95": 0.0}
    s = sorted(latencies)
    p95 = s[min(len(s) - 1, max(0, int(0.95 * (len(s) - 1))))]
    return {
        "avg": round(sum(s) / len(s), 4),
        "median": round(statistics.median(s), 4),
        "p95": round(p95, 4),
    }


def run_single_variant(
    method_name: str,
    questions: list[dict[str, Any]],
    per_q_retrieval: list[tuple[list[tuple[str, float]], str, list[str]]],
    client: Any,
    max_tokens: int,
    is_mock: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run concurrent LLM generation for one method and collect exact latency/token stats."""
    client.reset_stats()
    workers = 1 if is_mock else max(1, min(getattr(client, "concurrency", 8), len(questions)))
    prompts = [
        PROMPT_TAG_GENERATION.format(question=q["question"], context_data=ctx)
        for q, (_, ctx, _) in zip(questions, per_q_retrieval)
    ]

    results: list[dict[str, Any] | None] = [None] * len(questions)
    t_wall0 = time.perf_counter()

    def _infer_one(idx: int) -> tuple[int, str, float]:
        t0 = time.perf_counter()
        ans = client.complete(prompts[idx], max_tokens=max_tokens)
        dt = round(time.perf_counter() - t0, 4)
        return idx, ans, dt

    done_count = 0
    if workers <= 1:
        for idx in range(len(questions)):
            i, ans, dt = _infer_one(idx)
            top_doms, ctx, inc_doms = per_q_retrieval[i]
            results[i] = {
                "qid": questions[i]["qid"],
                "method": method_name,
                "answer": ans,
                "retrieved_context": ctx,
                "latency_sec": dt,
                "llm_calls": 1,
                "retrieved_domains": [{"domain": d, "score": s} for d, s in top_doms],
                "context_domains": inc_doms,
                "context_est_tokens": est_tokens(ctx),
            }
            done_count += 1
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_infer_one, idx) for idx in range(len(questions))]
            for fut in as_completed(futs):
                i, ans, dt = fut.result()
                top_doms, ctx, inc_doms = per_q_retrieval[i]
                results[i] = {
                    "qid": questions[i]["qid"],
                    "method": method_name,
                    "answer": ans,
                    "retrieved_context": ctx,
                    "latency_sec": dt,
                    "llm_calls": 1,
                    "retrieved_domains": [{"domain": d, "score": s} for d, s in top_doms],
                    "context_domains": inc_doms,
                    "context_est_tokens": est_tokens(ctx),
                }
                done_count += 1
                if done_count % 20 == 0 or done_count == len(questions):
                    print(f"[{method_name}] {done_count}/{len(questions)} done", flush=True)

    wall_sec = round(time.perf_counter() - t_wall0, 4)
    rows = [r for r in results if r is not None]
    lat_stats = summarize_latencies([r["latency_sec"] for r in rows])
    avg_ctx_tok = round(sum(r["context_est_tokens"] for r in rows) / max(1, len(rows)), 1)

    variant_stats = {
        "method": method_name,
        "num_questions": len(rows),
        "wall_elapsed_sec": wall_sec,
        "latency_sec": lat_stats,
        "avg_context_est_tokens": avg_ctx_tok,
        "llm_stats": client.get_stats(),
    }
    return rows, variant_stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TagRAG Stage 2 inference and ablations.")
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--questions", type=Path, default=None)
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--outputs-dir", type=Path, default=None)
    parser.add_argument(
        "--variants",
        type=str,
        default="full,wo_chain,wo_fusion,inc_v1_v2",
        help="Comma-separated variants among: full,wo_chain,wo_fusion,inc_v1_v2",
    )
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--max-context-tokens", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    questions_path = args.questions or Path(cfg["paths"]["questions_file"])
    artifacts_dir = args.artifacts_dir or Path(cfg["paths"]["artifacts_dir"])
    outputs_dir = args.outputs_dir or Path(cfg["paths"]["outputs_dir"]) / "inference"
    top_k = args.top_k if args.top_k is not None else int(cfg["rag"].get("top_k_domains", 3))
    max_ctx_tok = args.max_context_tokens if args.max_context_tokens is not None else int(cfg["rag"].get("max_context_tokens", 4096))

    requested_variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    valid_variants = {"full", "wo_chain", "wo_fusion", "inc_v1_v2"}
    for v in requested_variants:
        if v not in valid_variants:
            raise ValueError(f"Unknown variant '{v}'. Valid choices: {sorted(valid_variants)}")

    questions = [json.loads(l) for l in questions_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit is not None:
        questions = questions[: args.limit]
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # Determine required snapshots
    needed_versions: set[str] = set()
    if any(v in requested_variants for v in ("full", "wo_chain", "wo_fusion")):
        needed_versions.add("v3")
    if "inc_v1_v2" in requested_variants:
        needed_versions.update(["v1", "v2"])

    snapshots = {ver: load_snapshot(artifacts_dir, ver) for ver in sorted(needed_versions)}

    # Prepare retrieval representations cleanly BEFORE freeing GPU embedder
    t_emb0 = time.perf_counter()
    embed_device = "mock_lexical"
    retrieval_cache: dict[tuple[str, str], list[tuple[list[tuple[str, float]], str, list[str]]]] = {}

    if args.mock:
        for ver, snap in snapshots.items():
            graph = snap["graph"]
            summaries = snap["summaries"]
            dom_names = sorted(graph["Vd"].keys())

            if ver == "v3" and any(v in requested_variants for v in ("full", "wo_chain")) or ver in ("v1", "v2"):
                sum_texts = [f"{dn}: {summaries.get(dn, '')}" for dn in dom_names]
                need_full = (ver in ("v1", "v2")) or ("full" in requested_variants)
                need_wo_chain = (ver == "v3") and ("wo_chain" in requested_variants)
                per_q_full = []
                per_q_wo_chain = []
                for q in questions:
                    tops = lexical_top_k(q["question"], dom_names, sum_texts, top_k)
                    if need_full:
                        ctx, inc = build_context(tops, graph, summaries, use_chain=True, max_context_tokens=max_ctx_tok)
                        per_q_full.append((tops, ctx, inc))
                    if need_wo_chain:
                        ctx_nc, inc_nc = build_context(tops, graph, summaries, use_chain=False, max_context_tokens=max_ctx_tok)
                        per_q_wo_chain.append((tops, ctx_nc, inc_nc))
                if need_full:
                    retrieval_cache[(ver, "fused")] = per_q_full
                if need_wo_chain:
                    retrieval_cache[(ver, "fused_no_chain")] = per_q_wo_chain

            if ver == "v3" and "wo_fusion" in requested_variants:
                raw_lookup = {dn: build_raw_domain_text(dn, graph) for dn in dom_names}
                raw_texts = [f"{dn}: {raw_lookup[dn]}" for dn in dom_names]
                per_q_raw = []
                for q in questions:
                    tops = lexical_top_k(q["question"], dom_names, raw_texts, top_k)
                    ctx, inc = build_context(tops, graph, raw_lookup, use_chain=True, max_context_tokens=max_ctx_tok)
                    per_q_raw.append((tops, ctx, inc))
                retrieval_cache[("v3", "raw")] = per_q_raw
    else:
        import numpy as np  # type: ignore

        embedder = LazyBGEM3Embedder(cfg["embedding"])
        try:
            q_vecs = embedder.encode([q["question"] for q in questions])
            embed_device = embedder.used_device

            # Pre-encode fused VDB lookups
            for ver, snap in snapshots.items():
                graph = snap["graph"]
                summaries = snap["summaries"]

                need_fused = (ver in ("v1", "v2")) or (ver == "v3" and any(v in requested_variants for v in ("full", "wo_chain")))
                if need_fused:
                    dom_names, dom_vecs_list, _ = decode_vdb_domains(snap["dir"] / "vdb_domains.json")
                    dom_mat = np.asarray(dom_vecs_list, dtype=np.float32)
                    scores_mat = q_vecs @ dom_mat.T  # already L2-normalized

                    need_full = (ver in ("v1", "v2")) or ("full" in requested_variants)
                    need_wo_chain = (ver == "v3") and ("wo_chain" in requested_variants)
                    per_q_full = []
                    per_q_wo_chain = []
                    for qi in range(len(questions)):
                        row_scores = scores_mat[qi]
                        top_idx = np.argsort(-row_scores)[:top_k]
                        tops = [(dom_names[int(j)], round(float(row_scores[int(j)]), 4)) for j in top_idx]
                        if need_full:
                            ctx, inc = build_context(tops, graph, summaries, use_chain=True, max_context_tokens=max_ctx_tok)
                            per_q_full.append((tops, ctx, inc))
                        if need_wo_chain:
                            ctx_nc, inc_nc = build_context(tops, graph, summaries, use_chain=False, max_context_tokens=max_ctx_tok)
                            per_q_wo_chain.append((tops, ctx_nc, inc_nc))
                    if need_full:
                        retrieval_cache[(ver, "fused")] = per_q_full
                    if need_wo_chain:
                        retrieval_cache[(ver, "fused_no_chain")] = per_q_wo_chain

                if ver == "v3" and "wo_fusion" in requested_variants:
                    dom_names = sorted(graph["Vd"].keys())
                    raw_lookup = {dn: build_raw_domain_text(dn, graph) for dn in dom_names}
                    raw_texts = [f"{dn}: {raw_lookup[dn]}" for dn in dom_names]
                    print(f"[tagrag_infer] Encoding {len(raw_texts)} raw un-fused domain descriptions for wo_fusion...", flush=True)
                    raw_mat = embedder.encode(raw_texts)
                    scores_mat = q_vecs @ raw_mat.T
                    per_q_raw = []
                    for qi in range(len(questions)):
                        row_scores = scores_mat[qi]
                        top_idx = np.argsort(-row_scores)[:top_k]
                        tops = [(dom_names[int(j)], round(float(row_scores[int(j)]), 4)) for j in top_idx]
                        ctx, inc = build_context(tops, graph, raw_lookup, use_chain=True, max_context_tokens=max_ctx_tok)
                        per_q_raw.append((tops, ctx, inc))
                    retrieval_cache[("v3", "raw")] = per_q_raw
        finally:
            embedder.close()

    embedding_elapsed_sec = round(time.perf_counter() - t_emb0, 4)
    print(f"[tagrag_infer] Retrieval setup completed in {embedding_elapsed_sec}s (device={embed_device})", flush=True)

    # Run LLM inference
    client: Any = MockLLMClient() if args.mock else OpenAICompatibleClient(cfg["llm"])
    all_stats: dict[str, Any] = {
        "model": "MockLLMClient" if args.mock else cfg["llm"]["model"],
        "top_k": top_k,
        "max_context_tokens": max_ctx_tok,
        "max_tokens": args.max_tokens,
        "num_questions": len(questions),
        "embedding_elapsed_sec": embedding_elapsed_sec,
        "embedding_device": embed_device,
        "variants": {},
    }

    if "full" in requested_variants:
        rows, st = run_single_variant(
            "tagrag_full", questions, retrieval_cache[("v3", "fused")], client, args.max_tokens, args.mock
        )
        (outputs_dir / "tagrag_full.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
        )
        all_stats["variants"]["tagrag_full"] = st

    if "wo_chain" in requested_variants:
        rows, st = run_single_variant(
            "tagrag_wo_chain", questions, retrieval_cache[("v3", "fused_no_chain")], client, args.max_tokens, args.mock
        )
        (outputs_dir / "tagrag_wo_chain.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
        )
        all_stats["variants"]["tagrag_wo_chain"] = st

    if "wo_fusion" in requested_variants:
        rows, st = run_single_variant(
            "tagrag_wo_fusion", questions, retrieval_cache[("v3", "raw")], client, args.max_tokens, args.mock
        )
        (outputs_dir / "tagrag_wo_fusion.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
        )
        all_stats["variants"]["tagrag_wo_fusion"] = st

    if "inc_v1_v2" in requested_variants:
        rows_v1, st_v1 = run_single_variant(
            "tagrag_v1", questions, retrieval_cache[("v1", "fused")], client, args.max_tokens, args.mock
        )
        rows_v2, st_v2 = run_single_variant(
            "tagrag_v2", questions, retrieval_cache[("v2", "fused")], client, args.max_tokens, args.mock
        )
        combined = rows_v1 + rows_v2
        (outputs_dir / "tagrag_inc_v1_v2.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in combined) + "\n", encoding="utf-8"
        )
        all_stats["variants"]["tagrag_v1"] = st_v1
        all_stats["variants"]["tagrag_v2"] = st_v2

    (outputs_dir / "tagrag_infer_stats.json").write_text(
        json.dumps(all_stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[tagrag_infer] Done! Saved variants {requested_variants} and tagrag_infer_stats.json to {outputs_dir}", flush=True)


if __name__ == "__main__":
    main()
