#!/usr/bin/env python3
"""Aggregate indexing and query efficiency metrics across TagRAG variants and baselines (Pure Stdlib)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_json_optional(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_num(val: Any, digits: int = 1, suffix: str = "") -> str:
    if val is None:
        return "N/A"
    if isinstance(val, int) and digits == 0:
        return f"{val:,}{suffix}"
    if isinstance(val, (int, float)):
        return f"{val:,.{digits}f}{suffix}" if digits > 0 else f"{int(round(val)):,}{suffix}"
    return str(val)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build efficiency comparison table (JSON + Markdown).")
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    args = parser.parse_args()

    root = args.outputs_dir
    grouped = (root / "graph").is_dir() or (root / "inference").is_dir()
    graph_dir = root / "graph" if grouped else root
    inference_dir = root / "inference" if grouped else root
    out_dir = root / "efficiency" if grouped else root
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_json or (out_dir / "efficiency_comparison.json")
    out_md = args.out_md or (out_dir / "efficiency_comparison.md")

    build_metrics = read_json_optional(graph_dir / "tagrag_build_metrics.json")
    graph_metrics = read_json_optional(graph_dir / "graph_metrics.json")
    infer_stats = read_json_optional(inference_dir / "tagrag_infer_stats.json")
    zeroshot_stats = read_json_optional(inference_dir / "zeroshot_stats.json")
    naiverag_stats = read_json_optional(inference_dir / "naiverag_stats.json")
    lightrag_stats = read_json_optional(inference_dir / "lightrag_stats.json")

    tagrag_emb_sec = infer_stats.get("embedding_elapsed_sec") if infer_stats else None
    build_rounds = {r["round"]: r for r in (build_metrics or {}).get("rounds", [])}

    total_tagrag_build_sec = build_metrics.get("total_elapsed_sec") if build_metrics else None
    total_tagrag_build_calls = build_metrics.get("total_llm_calls") if build_metrics else None
    total_tagrag_prompt_tok = (
        sum(r.get("llm_stats", {}).get("prompt_tokens", 0) for r in build_rounds.values())
        if build_rounds
        else None
    )
    total_tagrag_comp_tok = (
        sum(r.get("llm_stats", {}).get("completion_tokens", 0) for r in build_rounds.values())
        if build_rounds
        else None
    )

    methods: dict[str, dict[str, Any]] = {}

    if zeroshot_stats:
        llm_s = zeroshot_stats.get("llm_stats", {})
        methods["zeroshot"] = {
            "index_elapsed_sec": 0.0,
            "index_llm_calls": 0,
            "index_total_tokens": 0,
            "query_wall_elapsed_sec": zeroshot_stats.get("wall_elapsed_sec"),
            "query_latency_avg_sec": zeroshot_stats.get("latency_sec", {}).get("avg"),
            "query_latency_p95_sec": zeroshot_stats.get("latency_sec", {}).get("p95"),
            "avg_context_est_tokens": 0.0,
            "query_llm_calls": llm_s.get("total_calls"),
            "query_total_tokens": (llm_s.get("prompt_tokens", 0) + llm_s.get("completion_tokens", 0)),
        }

    if naiverag_stats:
        llm_s = naiverag_stats.get("llm_stats", {})
        methods["naiverag"] = {
            "index_elapsed_sec": naiverag_stats.get("index_elapsed_sec"),
            "index_llm_calls": 0,
            "index_total_tokens": 0,
            "query_wall_elapsed_sec": naiverag_stats.get("query_elapsed_sec"),
            "query_latency_avg_sec": naiverag_stats.get("latency_sec", {}).get("avg"),
            "query_latency_p95_sec": naiverag_stats.get("latency_sec", {}).get("p95"),
            "avg_context_est_tokens": naiverag_stats.get("avg_context_est_tokens"),
            "query_llm_calls": llm_s.get("total_calls"),
            "query_total_tokens": (llm_s.get("prompt_tokens", 0) + llm_s.get("completion_tokens", 0)),
        }

    if lightrag_stats:
        idx_llm = lightrag_stats.get("index_llm_stats", {})
        q_llm = lightrag_stats.get("llm_stats", {})
        is_partial_resume_toks = bool(idx_llm.get("prior_total_calls", 0) > 0 and "prior_prompt_tokens" not in idx_llm)
        session_idx_toks = (idx_llm.get("prompt_tokens", 0) + idx_llm.get("completion_tokens", 0)) if idx_llm else None
        lr_entry: dict[str, Any] = {
            "index_elapsed_sec": lightrag_stats.get("index_elapsed_sec"),
            "index_llm_calls": idx_llm.get("total_calls"),
            "index_total_tokens": None if is_partial_resume_toks else session_idx_toks,
            "graph_stats": lightrag_stats.get("graph_stats"),
            "query_wall_elapsed_sec": lightrag_stats.get("query_elapsed_sec"),
            "query_latency_avg_sec": lightrag_stats.get("latency_sec", {}).get("avg"),
            "query_latency_p95_sec": lightrag_stats.get("latency_sec", {}).get("p95"),
            "avg_context_est_tokens": lightrag_stats.get("avg_context_est_tokens"),
            "query_llm_calls": q_llm.get("total_calls"),
            "query_total_tokens": (q_llm.get("prompt_tokens", 0) + q_llm.get("completion_tokens", 0)),
        }
        if is_partial_resume_toks:
            lr_entry["index_session_tokens_partial"] = session_idx_toks
            lr_entry["index_session_calls_partial"] = idx_llm.get("session_total_calls")
        methods["lightrag"] = lr_entry

    tagrag_cum_map = {
        "tagrag_v1": ["v1_vpo01"],
        "tagrag_v2": ["v1_vpo01", "v2_add_vpo02"],
        "tagrag_full": ["v1_vpo01", "v2_add_vpo02", "v3_add_vpo03"],
        "tagrag_wo_chain": ["v1_vpo01", "v2_add_vpo02", "v3_add_vpo03"],
        "tagrag_wo_fusion": ["v1_vpo01", "v2_add_vpo02", "v3_add_vpo03"],
    }
    if infer_stats:
        for var_name, vst in infer_stats.get("variants", {}).items():
            q_llm = vst.get("llm_stats", {})
            round_keys = tagrag_cum_map.get(var_name, [])
            matched_rounds = [build_rounds[rk] for rk in round_keys if rk in build_rounds]
            if matched_rounds:
                idx_sec = round(sum(r.get("elapsed_sec", 0.0) for r in matched_rounds), 3)
                idx_calls = sum(r.get("llm_stats", {}).get("total_calls", 0) for r in matched_rounds)
                idx_toks = sum(
                    r.get("llm_stats", {}).get("prompt_tokens", 0)
                    + r.get("llm_stats", {}).get("completion_tokens", 0)
                    for r in matched_rounds
                )
            elif var_name in ("tagrag_full", "tagrag_wo_chain", "tagrag_wo_fusion") and total_tagrag_build_sec is not None:
                idx_sec = total_tagrag_build_sec
                idx_calls = total_tagrag_build_calls
                idx_toks = (
                    (total_tagrag_prompt_tok + total_tagrag_comp_tok)
                    if (total_tagrag_prompt_tok is not None and total_tagrag_comp_tok is not None)
                    else None
                )
            else:
                idx_sec, idx_calls, idx_toks = None, None, None

            methods[var_name] = {
                "index_elapsed_sec": idx_sec,
                "index_llm_calls": idx_calls,
                "index_total_tokens": idx_toks,
                "embedding_setup_sec": tagrag_emb_sec,
                "query_wall_elapsed_sec": vst.get("wall_elapsed_sec"),
                "query_latency_avg_sec": vst.get("latency_sec", {}).get("avg"),
                "query_latency_p95_sec": vst.get("latency_sec", {}).get("p95"),
                "avg_context_est_tokens": vst.get("avg_context_est_tokens"),
                "query_llm_calls": q_llm.get("total_calls"),
                "query_total_tokens": (q_llm.get("prompt_tokens", 0) + q_llm.get("completion_tokens", 0)),
            }

    incremental_rows: list[dict[str, Any]] = []
    inc_meta = (graph_metrics or {}).get("incremental_summary", {})
    prev_vd = None
    cum_chunks = 0
    for r_key, ver_label in [("v1_vpo01", "v1 (+VPO_01)"), ("v2_add_vpo02", "v2 (+VPO_02)"), ("v3_add_vpo03", "v3 (+VPO_03)")]:
        r_info = build_rounds.get(r_key)
        if not r_info:
            continue
        gc = r_info.get("graph_counts", {})
        fc = r_info.get("fusion_counts", {})
        llm_s = r_info.get("llm_stats", {})
        c_round = r_info.get("num_chunks_in_round", 0)
        cum_chunks += c_round
        unchanged = fc.get("unchanged_domains_skipped", 0)
        reuse_pct = round(100.0 * unchanged / prev_vd, 2) if prev_vd else None
        incremental_rows.append(
            {
                "round": ver_label,
                "chunks_added": c_round,
                "chunks_total": cum_chunks,
                "Vo": gc.get("Vo"),
                "Vd": gc.get("Vd"),
                "Ed": gc.get("Ed"),
                "new_domains_fused": fc.get("new_domains_fused"),
                "resummarized": fc.get("existing_domains_resummarized"),
                "unchanged_skipped": unchanged,
                "reuse_rate_pct": reuse_pct,
                "elapsed_sec": r_info.get("elapsed_sec"),
                "llm_calls": llm_s.get("total_calls"),
            }
        )
        prev_vd = gc.get("Vd")

    payload = {
        "methods": methods,
        "incremental_summary": incremental_rows,
        "incremental_reuse_rates": inc_meta,
    }
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build Markdown tables
    md_lines = [
        "# Efficiency & Cost Comparison Across Methods",
        "",
        "## Table 1 — End-to-End Indexing & Query Efficiency",
        "",
        "| Method | Index Time (s) | Index LLM Calls | Index Tokens | Query Avg (s/q) | Query P95 (s) | Query Wall (s) | Avg Ctx Est. Tok | Query LLM Calls | Query Tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ordered_keys = [
        "zeroshot",
        "naiverag",
        "lightrag",
        "tagrag_full",
        "tagrag_wo_chain",
        "tagrag_wo_fusion",
        "tagrag_v1",
        "tagrag_v2",
    ]
    for k in ordered_keys:
        if k not in methods:
            continue
        m = methods[k]
        md_lines.append(
            f"| `{k}` | {fmt_num(m.get('index_elapsed_sec'), 1)} | {fmt_num(m.get('index_llm_calls'), 0)} | "
            f"{fmt_num(m.get('index_total_tokens'), 0)} | {fmt_num(m.get('query_latency_avg_sec'), 3)} | "
            f"{fmt_num(m.get('query_latency_p95_sec'), 3)} | {fmt_num(m.get('query_wall_elapsed_sec'), 1)} | "
            f"{fmt_num(m.get('avg_context_est_tokens'), 1)} | {fmt_num(m.get('query_llm_calls'), 0)} | "
            f"{fmt_num(m.get('query_total_tokens'), 0)} |"
        )

    lr_m = methods.get("lightrag", {})
    if lr_m.get("index_session_tokens_partial") is not None:
        n_chunks_lr = (lightrag_stats or {}).get("num_chunks_indexed", "all")
        prior_calls = ((lightrag_stats or {}).get("index_llm_stats") or {}).get("prior_total_calls")
        prior_sec = ((lightrag_stats or {}).get("index_llm_stats") or {}).get("prior_elapsed_sec")
        md_lines.extend([
            "",
            (
                f"> *Note (`lightrag`):* Index time (`{fmt_num(lr_m.get('index_elapsed_sec'), 1)}s`) and LLM calls "
                f"(`{fmt_num(lr_m.get('index_llm_calls'), 0)}`) are cumulative across resumed sessions indexing `{n_chunks_lr}` chunks "
                f"(prior sessions: `{fmt_num(prior_calls, 0)}` calls / `{fmt_num(prior_sec, 1)}s`; final resumed session: "
                f"`{fmt_num(lr_m.get('index_session_calls_partial'), 0)}` calls). Exact index token count "
                f"(`{fmt_num(lr_m.get('index_session_tokens_partial'), 0)}`) was logged only for the final resumed session, "
                f"so total index tokens are marked `N/A`."
            ),
        ])

    if incremental_rows:
        md_lines.extend([
            "",
            "## Table 2 — TagRAG 3-Round Incremental Update Scaling",
            "",
            "| Round | Chunks Total (+Added) | $|V_o|$ | $|V_d|$ | $|E_d|$ | New Fused | Resummarized | Unchanged Skipped | Reuse Rate | Elapsed (s) | LLM Calls |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for row in incremental_rows:
            r_str = f"{row['reuse_rate_pct']:.2f}%" if row["reuse_rate_pct"] is not None else "—"
            md_lines.append(
                f"| `{row['round']}` | {row['chunks_total']} (+{row['chunks_added']}) | "
                f"{fmt_num(row['Vo'], 0)} | {fmt_num(row['Vd'], 0)} | {fmt_num(row['Ed'], 0)} | "
                f"{fmt_num(row['new_domains_fused'], 0)} | {fmt_num(row['resummarized'], 0)} | "
                f"{fmt_num(row['unchanged_skipped'], 0)} | {r_str} | "
                f"{fmt_num(row['elapsed_sec'], 1)} | {fmt_num(row['llm_calls'], 0)} |"
            )

    md_lines.append("")
    out_md.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"[build_efficiency_table] Saved {out_json} and {out_md}", flush=True)


if __name__ == "__main__":
    main()
