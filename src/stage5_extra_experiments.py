#!/usr/bin/env python3
"""Stage 5 Extra Experiments — Cross-Domain (EXT_01) & Incremental v3->v4 (VPO_04).

Runs completely isolated from the frozen main CV04 outputs (`outputs/inference/`,
`outputs/evaluation/`), writing all results to `outputs/extra/`:
  1. EXT_01 (Vi-AI-NLP Wikipedia, 59 chunks, 8 QA: 4A + 4B):
     - Standalone TagRAG DAG with Root Domain "TRÍ TUỆ NHÂN TẠO VÀ XỬ LÝ NGÔN NGỮ TỰ NHIÊN"
     - Compares 4 methods under identical Qwen/Qwen3-4B + BGE-M3 + 3,200-token budget:
       `zeroshot`, `naiverag`, `tagrag_full`, `tagrag_hybrid`.
  2. VPO_04 (Truyền kỳ mạn lục — Nguyễn Dữ, 91 chunks, 8 QA: 4A + 4B):
     - Incremental `v3 -> v4` starting from `artifacts/tagrag_v3/` (if available),
       measuring exact domain reuse rate & Nguyễn Dữ vs Nguyễn Du OCR-merge behavior
       (falls back to standalone `vpo04_standalone` if `tagrag_v3` is not supplied).
     - Compares `zeroshot`, `naiverag`, `tagrag_full` (v4), `tagrag_hybrid` on 8 VPO_04 QA.
  3. Evaluation:
     - Layer 1 automatic metrics (ROUGE-L, BERTScore, BGE-M3 Cosine, Lexical & Semantic KFR)
       on Group B questions (`qx_005..008` for VPO_04, `qx_013..016` for EXT_01).
     - Layer 2 pairwise LLM-as-a-Judge (swapped A/B) for 4 key pairs:
       `tagrag_full_vs_zeroshot`, `tagrag_full_vs_naiverag`,
       `tagrag_hybrid_vs_tagrag_full`, `tagrag_hybrid_vs_naiverag`.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from llm_client import MockLLMClient, OpenAICompatibleClient, load_config  # noqa: E402
from prompts_vi import PROMPT_NAIVERAG_GENERATION, PROMPT_ZEROSHOT_QA  # noqa: E402
import stage1_tagrag_builder as s1  # noqa: E402
import stage2_baseline_naiverag as s2n  # noqa: E402
import stage2_tagrag_infer as s2t  # noqa: E402
import stage4_evaluate as ev  # noqa: E402
import stage5_tagrag_hybrid as s5h  # noqa: E402

EXTRA_PAIRS: list[tuple[str, str, str]] = [
    ("tagrag_full_vs_zeroshot", "tagrag_full", "zeroshot"),
    ("tagrag_full_vs_naiverag", "tagrag_full", "naiverag"),
    ("tagrag_hybrid_vs_tagrag_full", "tagrag_hybrid", "tagrag_full"),
    ("tagrag_hybrid_vs_naiverag", "tagrag_hybrid", "naiverag"),
]

EXT01_ROOT_NAME = "TRÍ TUỆ NHÂN TẠO VÀ XỬ LÝ NGÔN NGỮ TỰ NHIÊN"
EXT01_ROOT_DESC = (
    "Kho tri thức khoa học máy tính hiện đại về Trí tuệ nhân tạo, Học máy, Học sâu, "
    "Mạng nơ-ron, Kiến trúc Transformer, Mô hình ngôn ngữ lớn (LLM), Sơ đồ tri thức, "
    "Truy hồi thông tin, Học tăng cường và Thị giác máy tính."
)


# ---------------------------------------------------------------------------
# Snapshot Restore for Incremental v3 -> v4
# ---------------------------------------------------------------------------

def load_snapshot_into_builder(builder: s1.TagRAGGraphBuilder, snapshot_dir: Path) -> dict[str, Any]:
    """Restore full persistent TagRAGGraphBuilder state from an existing snapshot (e.g., tagrag_v3)."""
    graph_path = snapshot_dir / "graph.json"
    summ_path = snapshot_dir / "domain_summaries.json"
    if not graph_path.is_file() or not summ_path.is_file():
        raise FileNotFoundError(f"Snapshot missing graph.json or domain_summaries.json in {snapshot_dir}")

    g = json.loads(graph_path.read_text(encoding="utf-8"))
    summaries = json.loads(summ_path.read_text(encoding="utf-8"))

    builder.root_name = s1.normalize_tag_name(g.get("root_domain", builder.root_name))
    builder.vo = copy.deepcopy(g.get("Vo", {}))
    builder.eo = defaultdict(list)
    for rec in g.get("Eo", []):
        builder.eo[(rec["source"], rec["target"])] = list(rec.get("descriptions", []))

    builder.vd = copy.deepcopy(g.get("Vd", {}))
    builder.children_map = defaultdict(list, {k: list(v) for k, v in g.get("Ed_children", {}).items()})
    builder.parents_map = defaultdict(list, {k: list(v) for k, v in g.get("Ed_parents", {}).items()})
    builder.eod = copy.deepcopy(g.get("Eod", {}))
    builder.ocr_merges = list(g.get("ocr_merges", []))
    builder.cycles_prevented = list(g.get("cycles_prevented", []))

    # Rebuild OCR skeleton maps from restored canonical Vo & Vd names
    builder.obj_skeleton_map = {}
    for oname in builder.vo:
        if s1.is_eligible_for_ocr_merge(oname):
            skel = s1.vietnamese_ascii_skeleton(oname)
            builder.obj_skeleton_map.setdefault(skel, oname)

    builder.dom_skeleton_map = {}
    for dname in builder.vd:
        if s1.is_eligible_for_ocr_merge(dname):
            skel = s1.vietnamese_ascii_skeleton(dname)
            builder.dom_skeleton_map.setdefault(skel, dname)

    # Restore summaries & deterministic content hashes so unchanged domains skip resummarization
    builder.domain_summaries = dict(summaries)
    dom_to_objs = g.get("domain_to_objects", {})
    if not dom_to_objs:
        tmp_map: dict[str, list[str]] = defaultdict(list)
        for oname, info in builder.eod.items():
            dname = info.get("domain")
            if dname:
                tmp_map[dname].append(oname)
        dom_to_objs = dict(tmp_map)

    builder.domain_knowledge_hashes = {}
    for dname in builder.vd:
        if dname not in builder.domain_summaries:
            continue
        linked_objs = sorted(o for o in dom_to_objs.get(dname, []) if o in builder.vo)
        sig_payload = json.dumps(
            {
                "dom_descs": builder.vd[dname]["descriptions"],
                "objs": {o: builder.vo[o]["descriptions"] for o in linked_objs},
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        builder.domain_knowledge_hashes[dname] = hashlib.md5(sig_payload.encode("utf-8")).hexdigest()

    return {
        "restored_from": str(snapshot_dir),
        "prev_Vo": len(builder.vo),
        "prev_Vd": len(builder.vd),
        "prev_Ed": sum(len(v) for v in builder.children_map.values()),
        "prev_ocr_merges": len(builder.ocr_merges),
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Retrieval & 4-Method Inference for One Extra Dataset (EXT_01 or VPO_04)
# ---------------------------------------------------------------------------

def run_four_methods_for_scope(
    scope: str,
    questions: list[dict[str, Any]],
    naive_chunks: list[dict[str, Any]],
    tagrag_snapshot_dir: Path,
    cfg: dict[str, Any],
    client: Any,
    *,
    is_mock: bool = False,
    max_tokens: int = 768,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Run zeroshot, naiverag, tagrag_full, and tagrag_hybrid for one extra scope."""
    max_ctx_tok = int(cfg["rag"].get("max_context_tokens", 3200))
    top_k_domains = int(cfg["rag"].get("top_k_domains", 3))
    workers = 1 if is_mock else max(1, min(getattr(client, "concurrency", 6), len(questions)))

    # Load TagRAG snapshot
    graph = json.loads((tagrag_snapshot_dir / "graph.json").read_text(encoding="utf-8"))
    summaries = json.loads((tagrag_snapshot_dir / "domain_summaries.json").read_text(encoding="utf-8"))

    # --- 1. Zero-shot ---
    client.reset_stats()
    t0 = time.perf_counter()
    zs_prompts = [PROMPT_ZEROSHOT_QA.format(question=q["question"]) for q in questions]
    zs_answers = client.batch_complete(zs_prompts, max_tokens=max_tokens, concurrency=workers)
    zs_elapsed = round(time.perf_counter() - t0, 3)
    zs_rows = [
        {"qid": q["qid"], "scope": scope, "method": "zeroshot", "answer": ans, "retrieved_context": ""}
        for q, ans in zip(questions, zs_answers)
    ]

    # --- 2. Dense/Lexical Retrieval for NaiveRAG & TagRAG ---
    embedder = None
    naive_per_q: list[tuple[str, list[dict[str, Any]]]] = []
    tag_per_q: list[tuple[list[tuple[str, float]], str, list[str]]] = []

    if is_mock:
        chunk_vecs = [s2t.tf_vector(f"{c.get('book_title', '')} | {c.get('section', '')}\n{c['text']}") for c in naive_chunks]
        dom_names = sorted(summaries.keys())
        dom_texts = [f"{dn}: {summaries[dn]}" for dn in dom_names]
        for q in questions:
            # NaiveRAG lexical top-6
            q_tf, q_norm = s2t.tf_vector(q["question"])
            scored = []
            for ci, (c_tf, c_norm) in enumerate(chunk_vecs):
                sim = (sum(q_tf[t] * c_tf[t] for t in q_tf if t in c_tf) / (q_norm * c_norm)) if (q_norm > 1e-12 and c_norm > 1e-12) else 0.0
                scored.append((sim, ci))
            scored.sort(key=lambda x: (-x[0], x[1]))
            naive_per_q.append(s2n.assemble_chunk_context([(naive_chunks[ci], s) for s, ci in scored[:6]], max_ctx_tok))

            # TagRAG lexical top-k domains + chain
            top_doms = s2t.lexical_top_k(q["question"], dom_names, dom_texts, top_k_domains)
            ctx, used_doms = s2t.build_context(top_doms, graph, summaries, use_chain=True, max_context_tokens=max_ctx_tok)
            tag_per_q.append((top_doms, ctx, used_doms))
    else:
        import numpy as np  # type: ignore

        embedder = s2t.LazyBGEM3Embedder(cfg["embedding"])
        try:
            q_vecs = np.asarray(embedder.encode([q["question"] for q in questions]), dtype=np.float32)

            # NaiveRAG chunk embeddings
            chunk_texts = [f"{c.get('book_title', '')} | {c.get('section', '')}\n{c['text']}" for c in naive_chunks]
            c_vecs = np.asarray(embedder.encode(chunk_texts), dtype=np.float32)
            c_sims = q_vecs @ c_vecs.T

            # TagRAG domain embeddings (load vdb_domains.json if present, else encode summaries)
            vdb_path = tagrag_snapshot_dir / "vdb_domains.json"
            if vdb_path.is_file():
                dom_names, raw_vecs, _dim = s2t.decode_vdb_domains(vdb_path)
                d_vecs = np.asarray(raw_vecs, dtype=np.float32)
            else:
                dom_names = sorted(summaries.keys())
                d_vecs = np.asarray(embedder.encode([f"{dn}: {summaries[dn]}" for dn in dom_names]), dtype=np.float32)
            d_sims = q_vecs @ d_vecs.T

            for qi in range(len(questions)):
                top_ci = np.argsort(-c_sims[qi])[:6]
                naive_per_q.append(
                    s2n.assemble_chunk_context([(naive_chunks[int(ci)], float(c_sims[qi, ci])) for ci in top_ci], max_ctx_tok)
                )
                top_di = np.argsort(-d_sims[qi])[:top_k_domains]
                top_doms = [(dom_names[int(di)], float(d_sims[qi, di])) for di in top_di]
                ctx, used_doms = s2t.build_context(top_doms, graph, summaries, use_chain=True, max_context_tokens=max_ctx_tok)
                tag_per_q.append((top_doms, ctx, used_doms))
        finally:
            embedder.close()

    # --- 3. NaiveRAG Generation ---
    client.reset_stats()
    t0 = time.perf_counter()
    nr_prompts = [
        PROMPT_NAIVERAG_GENERATION.format(question=q["question"], context_data=ctx)
        for q, (ctx, _) in zip(questions, naive_per_q)
    ]
    nr_answers = client.batch_complete(nr_prompts, max_tokens=max_tokens, concurrency=workers)
    nr_elapsed = round(time.perf_counter() - t0, 3)
    nr_rows = [
        {
            "qid": q["qid"],
            "scope": scope,
            "method": "naiverag",
            "answer": ans,
            "retrieved_context": ctx,
            "retrieved_chunks": meta,
            "context_est_tokens": s2t.est_tokens(ctx),
        }
        for q, (ctx, meta), ans in zip(questions, naive_per_q, nr_answers)
    ]

    # --- 4. TagRAG Full Generation ---
    tag_rows, tag_stats = s2t.run_single_variant("tagrag_full", questions, tag_per_q, client, max_tokens=max_tokens, is_mock=is_mock)
    for r in tag_rows:
        r["scope"] = scope

    # --- 5. TagRAG-Hybrid Generation (1,200 summary + 2,000 NaiveRAG chunks <= 3,200 tok) ---
    client.reset_stats()
    t0 = time.perf_counter()
    hyb_ctxs = [
        s5h.build_hybrid_context(tr["retrieved_context"], nr["retrieved_context"], max_context_tokens=max_ctx_tok)
        for tr, nr in zip(tag_rows, nr_rows)
    ]
    hyb_prompts = [
        s5h.PROMPT_HYBRID_GENERATION.format(question=q["question"], context_data=hc["context_text"])
        for q, hc in zip(questions, hyb_ctxs)
    ]
    hyb_answers = client.batch_complete(hyb_prompts, max_tokens=max_tokens, concurrency=workers)
    hyb_elapsed = round(time.perf_counter() - t0, 3)
    hyb_rows = [
        {
            "qid": q["qid"],
            "scope": scope,
            "method": "tagrag_hybrid",
            "answer": ans,
            "retrieved_context": hc["context_text"],
            "context_est_tokens": hc["context_est_tokens"],
            "summary_tokens": hc["summary_tokens"],
            "chunk_tokens": hc["chunk_tokens"],
        }
        for q, hc, ans in zip(questions, hyb_ctxs, hyb_answers)
    ]

    method_rows = {
        "zeroshot": zs_rows,
        "naiverag": nr_rows,
        "tagrag_full": tag_rows,
        "tagrag_hybrid": hyb_rows,
    }
    stats = {
        "scope": scope,
        "num_questions": len(questions),
        "num_naive_chunks": len(naive_chunks),
        "zeroshot_wall_sec": zs_elapsed,
        "naiverag_wall_sec": nr_elapsed,
        "tagrag_full_wall_sec": tag_stats.get("wall_elapsed_sec"),
        "tagrag_hybrid_wall_sec": hyb_elapsed,
    }
    return method_rows, stats


# ---------------------------------------------------------------------------
# Evaluation & Markdown Report for Extra Experiments
# ---------------------------------------------------------------------------

def evaluate_extra_outputs(
    questions: list[dict[str, Any]],
    all_method_rows: dict[str, dict[str, dict[str, Any]]],
    out_dir: Path,
    *,
    skip_gpu_metrics: bool = False,
    device: str = "cuda:0",
    judge_client: Any | None = None,
    judge_tag: str = "qwen14b",
    reuse_cached_auto: bool = False,
) -> dict[str, Any]:
    """Compute Layer 1 metrics (per-scope & overall) and optional swapped Layer 2 Judge."""
    out_dir.mkdir(parents=True, exist_ok=True)
    scopes = ["VPO_04", "EXT_01"]

    auto_cache_path = out_dir / "extra_eval_auto.json"
    if (judge_client is not None or reuse_cached_auto) and auto_cache_path.is_file():
        cached = json.loads(auto_cache_path.read_text(encoding="utf-8"))
        auto_all = cached["overall"]
        auto_by_scope = cached["by_scope"]
    else:
        auto_by_scope = {}
        for sc in scopes:
            sc_qs = [q for q in questions if q["scope"] == sc]
            if not sc_qs:
                continue
            sc_methods = {
                m: {q["qid"]: all_method_rows[m][q["qid"]] for q in sc_qs if q["qid"] in all_method_rows[m]}
                for m in all_method_rows
            }
            auto_by_scope[sc] = ev.run_auto_metrics(
                sc_qs,
                sc_methods,
                device=device,
                skip_gpu_metrics=skip_gpu_metrics,
            )

        # Overall Layer 1 across all 8 Group B extra questions (28 key_facts)
        auto_all = ev.run_auto_metrics(questions, all_method_rows, device=device, skip_gpu_metrics=skip_gpu_metrics)
        auto_cache_path.write_text(
            json.dumps({"overall": auto_all, "by_scope": auto_by_scope}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    judge_summary: dict[str, Any] = {}
    if judge_client is not None:
        ev.run_judge_for_pairs(
            questions,
            all_method_rows,
            judge_client,
            judge_tag=judge_tag,
            outputs_dir=out_dir,
            selected_pairs=[p[0] for p in EXTRA_PAIRS],
            concurrency=1 if isinstance(judge_client, MockLLMClient) else 6,
            max_tokens=512,
        )

    # Aggregate any judge_*.jsonl files present in out_dir
    for pair_id, m_a, m_b in EXTRA_PAIRS:
        jpath = out_dir / f"judge_{judge_tag}_{pair_id}.jsonl"
        if not jpath.is_file():
            continue
        votes = load_jsonl(jpath)
        per_scope_res: dict[str, Any] = {}
        for sc in ["ALL"] + scopes:
            sub = votes if sc == "ALL" else [v for v in votes if v.get("scope") == sc]
            if not sub:
                continue
            pts = 0.0
            wins_both = 0
            ties = 0
            losses_both = 0
            consistent = 0
            for v in sub:
                res_o = v.get("combined", {}).get("Overall Winner", {})
                w_fwd = res_o.get("forward_winner")
                w_bwd = res_o.get("backward_winner")
                if res_o.get("consistent") is True or (w_fwd and w_fwd == w_bwd):
                    consistent += 1
                if w_fwd == m_a and w_bwd == m_a:
                    pts += 1.0
                    wins_both += 1
                elif w_fwd == m_b and w_bwd == m_b:
                    losses_both += 1
                else:
                    pts += 0.5
                    ties += 1
            per_scope_res[sc] = {
                "n": len(sub),
                "a_win_pct": round(100.0 * pts / len(sub), 2),
                "wins_both": wins_both,
                "ties": ties,
                "losses_both": losses_both,
                "pos_consistency_pct": round(100.0 * consistent / len(sub), 1),
            }
        judge_summary[pair_id] = {"method_a": m_a, "method_b": m_b, "judge_tag": judge_tag, "results": per_scope_res}

    summary = {"auto_overall": auto_all, "auto_by_scope": auto_by_scope, "judge_pairwise": judge_summary}
    (out_dir / "extra_eval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Render clean Markdown report
    build_metrics_path = out_dir / "extra_build_metrics.json"
    build_info = json.loads(build_metrics_path.read_text(encoding="utf-8")) if build_metrics_path.is_file() else {}
    lines = [
        "# Báo Cáo Thực Nghiệm Mở Rộng Stage 5 (`data/extra/`: `VPO_04` & `EXT_01`)",
        "",
    ]
    if build_info:
        lines.extend(["## 1. Xây dựng Đồ thị & Mở rộng Tăng dần (`v3 → v4` và `EXT_01`)", ""])
        for key in ("VPO_04", "EXT_01"):
            if key in build_info:
                b = build_info[key]
                gc = b.get("graph_counts", {})
                fc = b.get("fusion_counts", {})
                lines.append(
                    f"- **`{key}` (`{b.get('mode')}`):** `{b.get('num_chunks_in_round')}` chunks, "
                    f"elapsed `{b.get('elapsed_sec')}s`, LLM calls `{b.get('llm_stats', {}).get('total_calls')}`, "
                    f"`Vo={gc.get('Vo')}`, `Vd={gc.get('Vd')}`, `Ed={gc.get('Ed')}`, `is_valid_dag={gc.get('is_valid_dag')}`."
                )
                if b.get("reuse_rate_pct") is not None:
                    lines.append(
                        f"  - Tái sử dụng nút miền `v3 → v4`: **`{b['reuse_rate_pct']:.2f}%`** "
                        f"(giữ nguyên `{fc.get('unchanged_domains_skipped')}`, tóm tắt lại `{fc.get('existing_domains_resummarized')}`, thêm mới `{fc.get('new_domains_fused')}`)."
                    )
                if "nguyen_du_new_merges" in b:
                    lines.append(
                        f"  - Kiểm chứng va chạm `Nguyễn Dữ / Nguyễn Du` khi thêm `VPO_04`: `{len(b['nguyen_du_new_merges'])}` sự kiện mới (`{b['nguyen_du_new_merges'][:5]}`)."
                    )
        lines.append("")

    lines.extend(["## 2. Lớp 1 — Độ đo Tự động (Group B: `VPO_04` 16 facts + `EXT_01` 12 facts)", ""])
    for sc, sc_data in [("ALL (8 câu / 28 facts)", auto_all), ("VPO_04 (4 câu / 16 facts)", auto_by_scope.get("VPO_04")), ("EXT_01 (4 câu / 12 facts)", auto_by_scope.get("EXT_01"))]:
        if not sc_data:
            continue
        lines.extend([
            f"### {sc}",
            "",
            "| Method | ROUGE-L F1 | BERTScore F1 | BGE-M3 Cosine | Lexical KFR | Semantic KFR |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for m in ("zeroshot", "naiverag", "tagrag_full", "tagrag_hybrid"):
            if m not in sc_data["methods"]:
                continue
            r = sc_data["methods"][m]
            bs = f"{r['bertscore']['f1']:.4f}" if r.get("bertscore") else "N/A"
            cos = f"{r['bge_m3_ref_cosine']:.4f}" if r.get("bge_m3_ref_cosine") is not None else "N/A"
            n_kf = r.get("num_key_facts", sc_data.get("total_key_facts", 0))
            sem = f"{r['key_fact_semantic_recall']*100:.1f}% ({r['key_fact_semantic_hits']}/{n_kf})" if r.get("key_fact_semantic_recall") is not None else "N/A"
            lines.append(
                f"| `{m}` | {r['rouge_l']['f1']:.4f} | {bs} | {cos} | "
                f"{r['key_fact_lexical_recall']*100:.1f}% ({r['key_fact_lexical_hits']}/{n_kf}) | {sem} |"
            )
        lines.append("")

    if judge_summary:
        lines.extend([
            f"## 3. Lớp 2 — Pairwise LLM-as-a-Judge (`{judge_tag}`, đảo vị trí A/B)",
            "",
            "| Cặp so sánh (`A` vs `B`) | ALL (16 câu) | VPO_04 (8 câu) | EXT_01 (8 câu) | Pos. Consistency |",
            "|---|---:|---:|---:|---:|",
        ])
        for pair_id, pinfo in judge_summary.items():
            res = pinfo["results"]
            a_all = f"{res['ALL']['a_win_pct']:.2f}% ({res['ALL']['wins_both']}W/{res['ALL']['ties']}T/{res['ALL']['losses_both']}L)" if "ALL" in res else "N/A"
            a_v4 = f"{res['VPO_04']['a_win_pct']:.2f}%" if "VPO_04" in res else "N/A"
            a_ex = f"{res['EXT_01']['a_win_pct']:.2f}%" if "EXT_01" in res else "N/A"
            cons = f"{res['ALL']['pos_consistency_pct']:.1f}%" if "ALL" in res else "N/A"
            lines.append(f"| `{pinfo['method_a']}` vs `{pinfo['method_b']}` | **{a_all}** | {a_v4} | {a_ex} | {cons} |")
        lines.append("")

    (out_dir / "extra_eval_report.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Stage 5 Extra Experiments (VPO_04 incremental v3->v4 & EXT_01 cross-domain).")
    p.add_argument("--stage", choices=["build_and_infer", "eval_auto", "judge", "aggregate", "all_offline"], default="build_and_infer")
    p.add_argument("--config", type=Path, default=Path("config.json"))
    p.add_argument("--extra-dir", type=Path, default=Path("data/extra"))
    p.add_argument("--base-chunks", type=Path, default=Path("data/processed/corpus_chunks.jsonl"))
    p.add_argument("--v3-snapshot", type=Path, default=Path("artifacts/tagrag_v3"))
    p.add_argument("--artifacts-dir", type=Path, default=Path("artifacts/extra"))
    p.add_argument("--outputs-dir", type=Path, default=Path("outputs/extra"))
    p.add_argument("--scopes", default="VPO_04,EXT_01", help="Comma-separated: VPO_04,EXT_01")
    p.add_argument("--limit-chunks", type=int, default=None, help="Optional chunk cap for fast smoke tests")
    p.add_argument("--max-tokens", type=int, default=768)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--judge-tag", default="qwen14b")
    p.add_argument("--judge-model", default="Qwen/Qwen2.5-14B-Instruct-AWQ")
    p.add_argument("--judge-base-urls", default="http://127.0.0.1:8000/v1")
    p.add_argument("--mock", action="store_true")
    p.add_argument("--skip-embed", action="store_true")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    args.outputs_dir.mkdir(parents=True, exist_ok=True)
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    selected_scopes = [s.strip() for s in args.scopes.split(",") if s.strip()]
    all_extra_qs = load_jsonl(args.extra_dir / "extra_questions.jsonl")

    if args.stage in ("build_and_infer", "all_offline"):
        client = MockLLMClient() if args.mock else OpenAICompatibleClient(cfg["llm"])
        build_metrics_path = args.outputs_dir / "extra_build_metrics.json"
        build_metrics = json.loads(build_metrics_path.read_text(encoding="utf-8")) if build_metrics_path.is_file() else {}
        infer_stats_path = args.outputs_dir / "extra_infer_stats.json"
        infer_stats = json.loads(infer_stats_path.read_text(encoding="utf-8")) if infer_stats_path.is_file() else {}

        # 1. VPO_04 (Incremental v3 -> v4 if v3 snapshot exists, else standalone fallback)
        if "VPO_04" in selected_scopes:
            vpo04_chunks = load_jsonl(args.extra_dir / "extra_vpo04_chunks.jsonl")
            if args.limit_chunks:
                vpo04_chunks = vpo04_chunks[: args.limit_chunks]
            vpo04_qs = [q for q in all_extra_qs if q["scope"] == "VPO_04"]
            v4_dir = args.artifacts_dir / "tagrag_v4_vpo04"
            ckpt_dir = args.artifacts_dir / "ckpt_v4_vpo04"

            v4_ready = (v4_dir / "graph.json").is_file() and (v4_dir / "domain_summaries.json").is_file() and ("VPO_04" in build_metrics)
            if v4_ready and (args.skip_embed or (v4_dir / "vdb_domains.json").is_file()):
                print(f"[stage5_extra] Reusing completed VPO_04 snapshot at {v4_dir}", flush=True)
                naive_chunks_v4 = (load_jsonl(args.base_chunks) + vpo04_chunks) if build_metrics["VPO_04"].get("mode") == "incremental_v3_to_v4" else vpo04_chunks
            else:
                builder_v4 = s1.TagRAGGraphBuilder(cfg, client, checkpoint_dir=ckpt_dir)
                has_v3 = (args.v3_snapshot / "graph.json").is_file() and (args.v3_snapshot / "domain_summaries.json").is_file()
                if has_v3:
                    prev_info = load_snapshot_into_builder(builder_v4, args.v3_snapshot)
                    prev_merges_len = len(builder_v4.ocr_merges)
                    rm = builder_v4.process_round("v4_add_vpo04", vpo04_chunks, v4_dir, skip_embed=args.skip_embed)
                    rm["mode"] = "incremental_v3_to_v4"
                    rm["prev_snapshot"] = prev_info
                    prev_vd = max(1, prev_info["prev_Vd"])
                    rm["reuse_rate_pct"] = round(100.0 * rm["fusion_counts"]["unchanged_domains_skipped"] / prev_vd, 2)
                    new_merges = builder_v4.ocr_merges[prev_merges_len:]
                    rm["nguyen_du_new_merges"] = [
                        m for m in new_merges
                        if "nguyen du" in s1.vietnamese_ascii_skeleton(m.get("from", ""))
                        or "nguyen du" in s1.vietnamese_ascii_skeleton(m.get("to", ""))
                    ]
                    # Fair NaiveRAG scope: combined VPO_01..03 + VPO_04 chunks
                    naive_chunks_v4 = load_jsonl(args.base_chunks) + vpo04_chunks
                else:
                    print(f"[WARN] {args.v3_snapshot} not found — building standalone VPO_04 fallback.", flush=True)
                    rm = builder_v4.process_round("vpo04_standalone", vpo04_chunks, v4_dir, skip_embed=args.skip_embed)
                    rm["mode"] = "standalone_fallback"
                    naive_chunks_v4 = vpo04_chunks

                build_metrics["VPO_04"] = rm
                build_metrics_path.write_text(json.dumps(build_metrics, ensure_ascii=False, indent=2), encoding="utf-8")

            m_rows, m_stats = run_four_methods_for_scope(
                "VPO_04", vpo04_qs, naive_chunks_v4, v4_dir, cfg, client, is_mock=args.mock, max_tokens=args.max_tokens
            )
            for m, rows in m_rows.items():
                save_jsonl(args.outputs_dir / f"vpo04_{m}.jsonl", rows)
            infer_stats["VPO_04"] = m_stats

        # 2. EXT_01 (Standalone Cross-Domain AI/NLP)
        if "EXT_01" in selected_scopes:
            ext01_chunks = load_jsonl(args.extra_dir / "extra_ext01_chunks.jsonl")
            if args.limit_chunks:
                ext01_chunks = ext01_chunks[: args.limit_chunks]
            ext01_qs = [q for q in all_extra_qs if q["scope"] == "EXT_01"]
            ext_dir = args.artifacts_dir / "tagrag_ext01"
            ckpt_dir = args.artifacts_dir / "ckpt_ext01"

            cfg_ext = copy.deepcopy(cfg)
            cfg_ext["rag"]["root_domain_name"] = EXT01_ROOT_NAME
            cfg_ext["rag"]["root_domain_description"] = EXT01_ROOT_DESC
            builder_ext = s1.TagRAGGraphBuilder(cfg_ext, client, checkpoint_dir=ckpt_dir)
            rm_ext = builder_ext.process_round("ext01_standalone", ext01_chunks, ext_dir, skip_embed=args.skip_embed)
            rm_ext["mode"] = "cross_domain_standalone"
            rm_ext["root_domain"] = EXT01_ROOT_NAME
            build_metrics["EXT_01"] = rm_ext
            build_metrics_path.write_text(json.dumps(build_metrics, ensure_ascii=False, indent=2), encoding="utf-8")

            m_rows, m_stats = run_four_methods_for_scope(
                "EXT_01", ext01_qs, ext01_chunks, ext_dir, cfg_ext, client, is_mock=args.mock, max_tokens=args.max_tokens
            )
            for m, rows in m_rows.items():
                save_jsonl(args.outputs_dir / f"ext01_{m}.jsonl", rows)
            infer_stats["EXT_01"] = m_stats

        infer_stats_path.write_text(json.dumps(infer_stats, ensure_ascii=False, indent=2), encoding="utf-8")
        print("[stage5_extra] Build & inference complete.", flush=True)

    # Collect saved method rows for evaluation
    if args.stage in ("eval_auto", "judge", "aggregate", "all_offline"):
        all_methods: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in ("zeroshot", "naiverag", "tagrag_full", "tagrag_hybrid")}
        for prefix in ("vpo04", "ext01"):
            for m in all_methods:
                fp = args.outputs_dir / f"{prefix}_{m}.jsonl"
                if fp.is_file():
                    for r in load_jsonl(fp):
                        all_methods[m][r["qid"]] = r
        active_qs = [q for q in all_extra_qs if q["qid"] in all_methods["tagrag_full"]]

        j_client = None
        if args.stage == "judge":
            j_cfg = dict(cfg["llm"])
            j_cfg["model"] = args.judge_model
            j_cfg["base_urls"] = [u.strip() for u in args.judge_base_urls.split(",") if u.strip()]
            j_cfg["base_url"] = j_cfg["base_urls"][0]
            j_cfg["temperature"] = 0.0
            j_cfg["concurrency"] = 6
            j_client = MockLLMClient() if args.mock else OpenAICompatibleClient(j_cfg)

        evaluate_extra_outputs(
            active_qs,
            all_methods,
            args.outputs_dir,
            skip_gpu_metrics=(args.mock or args.stage in ("all_offline", "aggregate")),
            device=args.device,
            judge_client=j_client,
            judge_tag=args.judge_tag,
            reuse_cached_auto=(args.stage == "aggregate"),
        )
        print(f"[stage5_extra] Saved evaluation summary & report to {args.outputs_dir}", flush=True)


if __name__ == "__main__":
    main()
