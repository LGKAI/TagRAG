#!/usr/bin/env python3
"""Analyze TagRAG hierarchical domain graphs (v1/v2/v3) using pure Python stdlib.

Computes topology & degree statistics, Kahn's DAG verification, incremental reuse
rates, exact BGE-M3 Semantic Inheritance cosine similarities (TagRAG Appendix B.3),
quantitative audits of OCR merges and cycle prevention, and renders a representative
vector DAG diagram (`dag_sample.svg`) plus a Markdown report (`graph_analysis_report.md`).
"""

from __future__ import annotations

import argparse
import array
import base64
import html
import json
import math
import random
import re
import statistics
import sys
import unicodedata
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Embedding Decoding & Vector Math (Pure Stdlib)
# ---------------------------------------------------------------------------

def load_vdb_embeddings(vdb_path: Path) -> tuple[dict[str, list[float]], int]:
    """Decode NanoVectorDB base64 float32 matrix into {domain_name: vector}."""
    payload = json.loads(vdb_path.read_text(encoding="utf-8"))
    dim = int(payload["embedding_dim"])
    records = payload["data"]
    raw_bytes = base64.b64decode(payload["matrix"])
    arr = array.array("f")
    arr.frombytes(raw_bytes)
    if sys.byteorder == "big":
        arr.byteswap()

    expected = len(records) * dim
    if len(arr) != expected:
        raise ValueError(
            f"Vector byte length mismatch in {vdb_path}: got {len(arr)} floats, expected {expected}"
        )

    emb_map: dict[str, list[float]] = {}
    for i, rec in enumerate(records):
        dn = rec.get("domain_name") or rec.get("__id__")
        start = i * dim
        emb_map[dn] = list(arr[start : start + dim])
    return emb_map, dim


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    denom = math.sqrt(na) * math.sqrt(nb)
    if denom <= 1e-12:
        return 0.0
    return dot / denom


def summarize_distribution(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "min": None, "max": None, "mean": None, "std": None, "median": None, "p10": None, "p90": None}
    s = sorted(values)
    n = len(s)
    mean_v = sum(s) / n
    std_v = statistics.pstdev(s) if n > 1 else 0.0
    med_v = statistics.median(s)
    p10_v = s[min(n - 1, max(0, int(0.10 * (n - 1))))]
    p90_v = s[min(n - 1, max(0, int(0.90 * (n - 1))))]
    return {
        "count": n,
        "min": round(s[0], 4),
        "max": round(s[-1], 4),
        "mean": round(mean_v, 4),
        "std": round(std_v, 4),
        "median": round(med_v, 4),
        "p10": round(p10_v, 4),
        "p90": round(p90_v, 4),
    }


# ---------------------------------------------------------------------------
# Topology, DAG Check & Degree Stats
# ---------------------------------------------------------------------------

def kahn_dag_check(
    nodes: set[str],
    ed_children: dict[str, list[str]],
    root_domain: str,
) -> tuple[bool, int]:
    """Verify DAG acyclicity via Kahn's algorithm and compute max topological depth from root."""
    indeg: dict[str, int] = {n: 0 for n in nodes}
    adj: dict[str, list[str]] = defaultdict(list)
    for parent, children in ed_children.items():
        if parent not in nodes:
            continue
        for child in children:
            if child in nodes:
                adj[parent].append(child)
                indeg[child] = indeg.get(child, 0) + 1

    queue = deque([n for n, d in indeg.items() if d == 0])
    depth: dict[str, int] = {n: 0 for n in queue}
    if root_domain in nodes:
        depth[root_domain] = 0

    visited = 0
    while queue:
        u = queue.popleft()
        visited += 1
        du = depth.get(u, 0)
        for v in adj.get(u, []):
            if du + 1 > depth.get(v, 0):
                depth[v] = du + 1
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)

    is_valid = visited == len(nodes)
    max_depth = max(depth.values()) if depth else 0
    return is_valid, max_depth


def punct_space_skeleton(text: str) -> str:
    """Normalize punctuation/underscores/whitespace while keeping Vietnamese diacritics."""
    s = unicodedata.normalize("NFC", text).strip().upper()
    s = re.sub(r"[^0-9A-ZÀ-Ỹ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


# ---------------------------------------------------------------------------
# Per-Version Analysis
# ---------------------------------------------------------------------------

def analyze_version(
    version_name: str,
    version_dir: Path,
    rng_seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute topology, inheritance cosine similarity, and OCR/cycle audit for one snapshot."""
    graph = json.loads((version_dir / "graph.json").read_text(encoding="utf-8"))
    summaries = json.loads((version_dir / "domain_summaries.json").read_text(encoding="utf-8"))
    emb_map, emb_dim = load_vdb_embeddings(version_dir / "vdb_domains.json")

    root_domain: str = graph["root_domain"]
    vo: dict[str, Any] = graph["Vo"]
    eo: list[dict[str, Any]] = graph["Eo"]
    vd: dict[str, Any] = graph["Vd"]
    ed_children: dict[str, list[str]] = graph["Ed_children"]
    ed_parents: dict[str, list[str]] = graph["Ed_parents"]
    eod: dict[str, Any] = graph["Eod"]
    dom_to_objs: dict[str, list[str]] = graph["domain_to_objects"]
    ocr_merges: list[dict[str, Any]] = graph.get("ocr_merges", [])
    cycles_prevented: list[dict[str, Any]] = graph.get("cycles_prevented", [])

    nodes = set(vd.keys())
    ed_count = sum(len(ch) for ch in ed_children.values())
    is_valid_dag, max_topo_depth = kahn_dag_check(nodes, ed_children, root_domain)

    # Level distribution
    level_counts: Counter[str] = Counter()
    for d_info in vd.values():
        level_counts[f"L{int(d_info['level'])}"] += 1

    # Degree stats
    out_deg_all = [len(ed_children.get(d, [])) for d in vd]
    out_deg_no_root = [len(ed_children.get(d, [])) for d in vd if d != root_domain]
    in_deg_all = [len(ed_parents.get(d, [])) for d in vd]
    in_deg_no_root = [len(ed_parents.get(d, [])) for d in vd if d != root_domain]
    multi_parent_nodes = sum(1 for d in in_deg_no_root if d >= 2)

    top_out_hubs = sorted(
        [(d, len(ed_children.get(d, [])), int(vd[d]["level"])) for d in vd if d != root_domain],
        key=lambda x: (-x[1], x[0]),
    )[:10]
    top_multi_parent = sorted(
        [(d, len(ed_parents.get(d, [])), int(vd[d]["level"])) for d in vd if d != root_domain],
        key=lambda x: (-x[1], x[0]),
    )[:10]

    # Objects per domain
    obj_counts = [len(dom_to_objs.get(d, [])) for d in vd]
    obj_counts_nonzero = [c for c in obj_counts if c > 0]
    top_object_domains = sorted(
        [(d, len(dom_to_objs.get(d, [])), int(vd[d]["level"])) for d in vd],
        key=lambda x: (-x[1], x[0]),
    )[:10]

    # Summary word lengths
    summary_word_counts = [len(summaries.get(d, "").split()) for d in vd]

    # Semantic Inheritance Cosine Similarity (TagRAG Appendix B.3)
    edge_sims_by_layer: dict[str, list[float]] = defaultdict(list)
    all_edge_sims: list[float] = []
    edge_pairs_undirected: set[tuple[str, str]] = set()

    for parent, children in ed_children.items():
        if parent not in emb_map or parent not in vd:
            continue
        lp = int(vd[parent]["level"])
        vp = emb_map[parent]
        for child in children:
            if child not in emb_map or child not in vd:
                continue
            lc = int(vd[child]["level"])
            sim = cosine_similarity(vp, emb_map[child])
            edge_sims_by_layer[f"L{lp}->L{lc}"].append(sim)
            all_edge_sims.append(sim)
            edge_pairs_undirected.add((parent, child))
            edge_pairs_undirected.add((child, parent))

    root_to_layer_sims: dict[str, list[float]] = defaultdict(list)
    if root_domain in emb_map:
        v_root = emb_map[root_domain]
        for dn, d_info in vd.items():
            if dn == root_domain or dn not in emb_map:
                continue
            lvl = int(d_info["level"])
            root_to_layer_sims[f"L0->L{lvl}"].append(cosine_similarity(v_root, emb_map[dn]))

    # Random non-edge baseline (seeded)
    rng = random.Random(rng_seed)
    emb_keys = sorted(emb_map.keys())
    random_sims: list[float] = []
    seen_random: set[tuple[str, str]] = set()
    target_samples = 2000
    max_attempts = 20000
    attempts = 0
    while len(random_sims) < target_samples and attempts < max_attempts and len(emb_keys) >= 2:
        attempts += 1
        u = emb_keys[rng.randrange(len(emb_keys))]
        v = emb_keys[rng.randrange(len(emb_keys))]
        if u == v or (u, v) in edge_pairs_undirected:
            continue
        pair = (u, v) if u < v else (v, u)
        if pair in seen_random:
            continue
        seen_random.add(pair)
        random_sims.append(cosine_similarity(emb_map[u], emb_map[v]))

    all_edge_summary = summarize_distribution(all_edge_sims)
    random_summary = summarize_distribution(random_sims)
    delta_mean = None
    if all_edge_summary["mean"] is not None and random_summary["mean"] is not None:
        delta_mean = round(all_edge_summary["mean"] - random_summary["mean"], 4)

    # OCR Merge Audit
    ocr_by_kind = Counter(ev.get("kind", "unknown") for ev in ocr_merges)
    unique_ocr_counter: Counter[tuple[str, str, str]] = Counter()
    bucket_counts: Counter[str] = Counter()
    diacritic_rules_counter: Counter[tuple[str, str, str]] = Counter()
    format_rules_counter: Counter[tuple[str, str, str]] = Counter()

    for ev in ocr_merges:
        kind = str(ev.get("kind", "unknown"))
        src = str(ev.get("from", ""))
        dst = str(ev.get("to", ""))
        key = (kind, src, dst)
        unique_ocr_counter[key] += 1
        if punct_space_skeleton(src) == punct_space_skeleton(dst):
            bucket_counts["format_punctuation_only"] += 1
            format_rules_counter[key] += 1
        else:
            bucket_counts["diacritic_or_tone_diff"] += 1
            diacritic_rules_counter[key] += 1

    diacritic_rules_list = [
        {"kind": k, "from": s, "to": t, "count": cnt}
        for (k, s, t), cnt in diacritic_rules_counter.most_common()
    ]
    format_rules_sample = [
        {"kind": k, "from": s, "to": t, "count": cnt}
        for (k, s, t), cnt in format_rules_counter.most_common(15)
    ]

    # Cycle Prevention Audit
    cycle_pair_counter: Counter[tuple[str, str]] = Counter()
    cycle_pair_objects: dict[tuple[str, str], list[str]] = defaultdict(list)
    for ev in cycles_prevented:
        pair = (str(ev.get("parent", "")), str(ev.get("child", "")))
        cycle_pair_counter[pair] += 1
        obj = str(ev.get("object", ""))
        if obj and obj not in cycle_pair_objects[pair] and len(cycle_pair_objects[pair]) < 3:
            cycle_pair_objects[pair].append(obj)

    top_cycles = [
        {
            "parent": p,
            "child": c,
            "count": cnt,
            "sample_objects": cycle_pair_objects[(p, c)],
        }
        for (p, c), cnt in cycle_pair_counter.most_common(15)
    ]

    metrics = {
        "version": version_name,
        "root_domain": root_domain,
        "embedding_dim": emb_dim,
        "counts": {
            "Vo": len(vo),
            "Eo": len(eo),
            "Vd": len(vd),
            "Ed": ed_count,
            "Eod": len(eod),
            "domains_with_objects": len(dom_to_objs),
            "levels": dict(sorted(level_counts.items())),
        },
        "dag_verification": {
            "is_valid_dag": is_valid_dag,
            "max_topological_depth": max_topo_depth,
            "max_node_level": max((int(v["level"]) for v in vd.values()), default=0),
            "multi_parent_nodes": multi_parent_nodes,
            "multi_parent_ratio": round(multi_parent_nodes / max(1, len(vd) - 1), 4),
        },
        "degree_stats": {
            "out_degree_all": summarize_distribution([float(x) for x in out_deg_all]),
            "out_degree_excl_root": summarize_distribution([float(x) for x in out_deg_no_root]),
            "in_degree_excl_root": summarize_distribution([float(x) for x in in_deg_no_root]),
            "objects_per_domain_all": summarize_distribution([float(x) for x in obj_counts]),
            "objects_per_domain_nonzero": summarize_distribution([float(x) for x in obj_counts_nonzero]),
            "top_out_hubs_excl_root": [
                {"domain": d, "out_degree": deg, "level": lvl} for d, deg, lvl in top_out_hubs
            ],
            "top_multi_parent_nodes": [
                {"domain": d, "in_degree": deg, "level": lvl} for d, deg, lvl in top_multi_parent
            ],
            "top_object_domains": [
                {"domain": d, "num_objects": cnt, "level": lvl} for d, cnt, lvl in top_object_domains
            ],
        },
        "summary_word_counts": summarize_distribution([float(x) for x in summary_word_counts]),
        "semantic_inheritance": {
            "all_edges": all_edge_summary,
            "by_edge_layer": {
                k: summarize_distribution(v) for k, v in sorted(edge_sims_by_layer.items())
            },
            "root_to_layer": {
                k: summarize_distribution(v) for k, v in sorted(root_to_layer_sims.items())
            },
            "random_non_edge_baseline": random_summary,
            "edge_minus_random_mean_delta": delta_mean,
        },
        "ocr_merge_audit": {
            "total_events": len(ocr_merges),
            "unique_rules": len(unique_ocr_counter),
            "by_kind": dict(ocr_by_kind),
            "by_bucket": dict(bucket_counts),
            "unique_diacritic_or_tone_rules_count": len(diacritic_rules_list),
            "diacritic_or_tone_rules": diacritic_rules_list,
            "format_punctuation_sample": format_rules_sample,
        },
        "cycle_prevention_audit": {
            "total_events": len(cycles_prevented),
            "unique_blocked_pairs": len(cycle_pair_counter),
            "top_blocked_pairs": top_cycles,
        },
    }
    return metrics, graph


# ---------------------------------------------------------------------------
# Representative Subtree Selection + Vector SVG & Mermaid Generation
# ---------------------------------------------------------------------------

def _pick_representative_subtree(graph: dict[str, Any]) -> dict[str, Any]:
    """Select a clean, balanced 3-branch subtree from tagrag_v3 covering L0 -> L1 -> L2 -> L3 -> Vo."""
    root = graph["root_domain"]
    vd = graph["Vd"]
    ed_children = graph["Ed_children"]
    dom_to_objs = graph["domain_to_objects"]

    def subtree_score(dn: str) -> int:
        # Score a node by its direct objects + direct child count for balanced richness
        return len(dom_to_objs.get(dn, [])) + 3 * len(ed_children.get(dn, []))

    l1_candidates = [
        c for c in ed_children.get(root, [])
        if c in vd and int(vd[c]["level"]) == 1 and len(ed_children.get(c, [])) >= 2
    ]
    # Try to pick 3 thematically distinct L1 branches (Literature/Từ, Confucian/History, Zen/Buddhism)
    keywords_buckets = [
        ("nho_han", ["NHO", "TRỊ", "HÁN", "SỬ", "ĐẠO", "CHÍNH TRỊ"]),
        ("thien_phat", ["THIỀN", "PHẬT", "LÝ", "TRẦN"]),
        ("van_tu", ["THƠ", "TỪ", "VĂN", "NGHỆ THUẬT", "THI CA"]),
    ]
    selected_l1: list[str] = []
    l1_sorted = sorted(l1_candidates, key=lambda d: (-subtree_score(d), d))
    for _, kw_list in keywords_buckets:
        for cand in l1_sorted:
            if cand in selected_l1:
                continue
            if any(kw in cand for kw in kw_list):
                selected_l1.append(cand)
                break
    for cand in l1_sorted:
        if len(selected_l1) >= 3:
            break
        if cand not in selected_l1:
            selected_l1.append(cand)

    nodes: list[dict[str, Any]] = [{"id": "n0", "label": root, "level": 0, "kind": "domain"}]
    edges: list[tuple[str, str]] = []
    seen_edges: set[tuple[str, str]] = set()
    node_id_map: dict[tuple[str, str], str] = {("domain", root): "n0"}
    counter = 1

    def add_edge(u: str, v: str) -> None:
        if (u, v) not in seen_edges:
            seen_edges.add((u, v))
            edges.append((u, v))

    def get_or_add(label: str, level: int, kind: str) -> str:
        nonlocal counter
        key = (kind, label)
        if key in node_id_map:
            return node_id_map[key]
        nid = f"n{counter}"
        counter += 1
        node_id_map[key] = nid
        nodes.append({"id": nid, "label": label, "level": level, "kind": kind})
        return nid

    for l1 in selected_l1[:3]:
        l1_id = get_or_add(l1, 1, "domain")
        add_edge("n0", l1_id)

        l2_cands = sorted(
            [c for c in ed_children.get(l1, []) if c in vd and int(vd[c]["level"]) == 2],
            key=lambda d: (-len(ed_children.get(d, [])) - len(dom_to_objs.get(d, [])), d),
        )
        # Prefer L2 nodes that have distinct L3 children with >=1 objects
        with_l3 = [c for c in l2_cands if any(int(vd.get(g, {}).get("level", 0)) == 3 for g in ed_children.get(c, []))]
        without_l3 = [c for c in l2_cands if c not in with_l3]
        picked_l2 = (with_l3[:2] + without_l3)[:2]

        for l2 in picked_l2:
            l2_id = get_or_add(l2, 2, "domain")
            add_edge(l1_id, l2_id)

            l3_cands = sorted(
                [c for c in ed_children.get(l2, []) if c in vd and int(vd[c]["level"]) == 3],
                key=lambda d: (-len(dom_to_objs.get(d, [])), d),
            )
            if l3_cands:
                # Prefer an L3 whose object tag name differs from L3 domain name for clearer visualization
                l3 = next(
                    (c for c in l3_cands if any(o != c for o in dom_to_objs.get(c, []))),
                    l3_cands[0],
                )
                l3_id = get_or_add(l3, 3, "domain")
                add_edge(l2_id, l3_id)
                objs = [o for o in dom_to_objs.get(l3, []) if o != l3][:2] or dom_to_objs.get(l3, [])[:2]
                for obj in objs:
                    oid = get_or_add(obj, 4, "object")
                    add_edge(l3_id, oid)
            else:
                objs = dom_to_objs.get(l2, [])[:2]
                for obj in objs:
                    oid = get_or_add(obj, 4, "object")
                    add_edge(l2_id, oid)

    return {"nodes": nodes, "edges": edges}


def _wrap_label(text: str, max_chars: int = 20, max_lines: int = 3) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip() if cur else w
        if len(cand) <= max_chars:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = w
            if len(lines) == max_lines - 1:
                break
    if cur and len(lines) < max_lines:
        # Check if remaining text was truncated
        used_words = sum(len(l.split()) for l in lines) + len(cur.split())
        if used_words < len(words) and len(cur) > max_chars - 3:
            cur = cur[: max_chars - 1].rstrip() + "…"
        elif used_words < len(words):
            cur = cur + "…"
        lines.append(cur)
    return lines or [text[:max_chars]]


def render_dag_svg(subtree: dict[str, Any], out_svg: Path, stats_v3: dict[str, Any]) -> None:
    """Render clean layered hierarchical SVG diagram using pure Python stdlib."""
    nodes = subtree["nodes"]
    edges = subtree["edges"]

    by_level: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for n in nodes:
        by_level[n["level"]].append(n)

    width = 1480
    layer_y = {0: 105, 1: 245, 2: 405, 3: 565, 4: 720}
    # If there are no L3 nodes, pull L4 up slightly, else keep clean spacing
    box_w_by_lvl = {0: 360, 1: 250, 2: 205, 3: 185, 4: 150}
    box_h_by_lvl = {0: 66, 1: 66, 2: 68, 3: 68, 4: 58}
    height = 840

    palette = {
        0: ("#1E3A8A", "#DBEAFE", "#1E3A8A", "L0 Root Domain"),
        1: ("#0F766E", "#CCFBF1", "#115E59", "L1 Domain Tag"),
        2: ("#4338CA", "#E0E7FF", "#312E81", "L2 Domain Tag"),
        3: ("#B45309", "#FEF3C7", "#78350F", "L3 Domain Tag"),
        4: ("#475569", "#F1F5F9", "#334155", "Vo Object Tag"),
    }

    pos: dict[str, tuple[float, float, int, int]] = {}
    margin_x = 48
    usable_w = width - 2 * margin_x
    for lvl in sorted(by_level.keys()):
        layer_nodes = by_level[lvl]
        cnt = len(layer_nodes)
        bw = box_w_by_lvl.get(lvl, 160)
        bh = box_h_by_lvl.get(lvl, 60)
        step = usable_w / max(1, cnt)
        for idx, n in enumerate(layer_nodes):
            cx = margin_x + step * (idx + 0.5)
            cy = layer_y.get(lvl, 100 + lvl * 145)
            pos[n["id"]] = (cx, cy, bw, bh)

    counts = stats_v3["counts"]
    title = (
        f"TagRAG Hierarchical Knowledge Graph (v3 Sample Subtree) — "
        f"|Vd|={counts['Vd']:,}, |Ed|={counts['Ed']:,}, |Vo|={counts['Vo']:,}, "
        f"DAG Depth={stats_v3['dag_verification']['max_topological_depth']}"
    )

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" font-family="Inter, Arial, Helvetica, sans-serif">',
        '<defs>',
        '  <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        '    <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748B" />',
        '  </marker>',
        '  <filter id="shadow" x="-5%" y="-5%" width="110%" height="115%">',
        '    <feDropShadow dx="0" dy="2" stdDeviation="2.5" flood-color="#0F172A" flood-opacity="0.08"/>',
        '  </filter>',
        '</defs>',
        f'<rect width="{width}" height="{height}" fill="#FFFFFF" />',
        f'<text x="{width // 2}" y="36" text-anchor="middle" font-size="18" font-weight="700" fill="#0F172A">{html.escape(title)}</text>',
    ]

    # Legend
    lx = 60
    ly = 56
    for lvl in range(5):
        stroke, fill, txt_c, leg_label = palette[lvl]
        parts.append(f'<rect x="{lx}" y="{ly}" width="16" height="14" rx="3" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>')
        parts.append(f'<text x="{lx + 22}" y="{ly + 11.5}" font-size="12" fill="#334155">{html.escape(leg_label)}</text>')
        lx += 165

    # Draw edges behind nodes
    for u, v in edges:
        if u not in pos or v not in pos:
            continue
        x1, y1, _, bh1 = pos[u]
        x2, y2, _, bh2 = pos[v]
        sy = y1 + bh1 / 2
        ty = y2 - bh2 / 2 - 2
        mid_y = (sy + ty) / 2
        parts.append(
            f'<path d="M {x1:.1f} {sy:.1f} C {x1:.1f} {mid_y:.1f}, {x2:.1f} {mid_y:.1f}, {x2:.1f} {ty:.1f}" '
            f'fill="none" stroke="#94A3B8" stroke-width="1.6" marker-end="url(#arrow)" />'
        )

    # Draw nodes
    for n in nodes:
        nid = n["id"]
        lvl = n["level"]
        cx, cy, bw, bh = pos[nid]
        stroke, fill, txt_c, _ = palette.get(lvl, palette[4])
        rx = cx - bw / 2
        ry = cy - bh / 2
        dash = ' stroke-dasharray="4,3"' if lvl == 4 else ""
        parts.append(
            f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{bw}" height="{bh}" rx="8" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.8"{dash} filter="url(#shadow)" />'
        )
        max_c = 28 if lvl == 0 else (20 if lvl <= 2 else 17)
        lines = _wrap_label(n["label"], max_chars=max_c, max_lines=3)
        font_sz = 12.5 if lvl == 0 else (11 if lvl <= 3 else 10)
        line_h = font_sz + 3.5
        start_y = cy - (len(lines) - 1) * line_h / 2 + 4
        for li, line in enumerate(lines):
            parts.append(
                f'<text x="{cx:.1f}" y="{start_y + li * line_h:.1f}" text-anchor="middle" '
                f'font-size="{font_sz}" font-weight="{"700" if lvl <= 1 else "600"}" fill="{txt_c}">'
                f'{html.escape(line)}</text>'
            )

    parts.append("</svg>")
    out_svg.write_text("\n".join(parts), encoding="utf-8")


def render_mermaid_subgraph(subtree: dict[str, Any]) -> str:
    lines = ["```mermaid", "flowchart TD"]
    for n in subtree["nodes"]:
        nid = n["id"]
        lbl = n["label"].replace('"', "'")
        tag = f"L{n['level']}" if n["level"] <= 3 else "Vo"
        lines.append(f'    {nid}["{tag}: {lbl}"]')
    for u, v in subtree["edges"]:
        lines.append(f"    {u} --> {v}")
    lines.append("```")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Markdown Report Generation
# ---------------------------------------------------------------------------

def build_markdown_report(
    versions_metrics: dict[str, dict[str, Any]],
    build_metrics: dict[str, Any] | None,
    mermaid_block: str,
) -> str:
    v1 = versions_metrics.get("v1")
    v2 = versions_metrics.get("v2")
    v3 = versions_metrics.get("v3")
    bm_rounds = {r["round"]: r for r in (build_metrics or {}).get("rounds", [])}

    lines: list[str] = [
        "# TagRAG Knowledge Graph Structural & Semantic Analysis",
        "",
        "## 1. Quy mô Đồ thị, Tính hợp lệ DAG và Tái sử dụng Tăng dần (v1 → v2 → v3)",
        "",
        "| Snapshot | Chunks | $|V_o|$ | $|E_o|$ | $|V_d|$ | $|E_d|$ | L0 / L1 / L2 / L3 | Valid DAG | Multi-parent Nodes | Elapsed (s) | LLM Calls | Reuse Rate |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ]

    round_map = {"v1": "v1_vpo01", "v2": "v2_add_vpo02", "v3": "v3_add_vpo03"}
    prev_vd = None
    cum_chunks = 0
    for ver in ["v1", "v2", "v3"]:
        m = versions_metrics.get(ver)
        if not m:
            continue
        c = m["counts"]
        lv = c["levels"]
        lvl_str = f"{lv.get('L0', 0)} / {lv.get('L1', 0)} / {lv.get('L2', 0)} / {lv.get('L3', 0)}"
        r_info = bm_rounds.get(round_map[ver], {})
        chunks_in_round = r_info.get("num_chunks_in_round", 0)
        cum_chunks += chunks_in_round
        elapsed = r_info.get("elapsed_sec")
        calls = r_info.get("llm_stats", {}).get("total_calls")
        fc = r_info.get("fusion_counts", {})
        unchanged = fc.get("unchanged_domains_skipped", 0)
        reuse_str = f"{unchanged}/{prev_vd} ({100.0 * unchanged / prev_vd:.1f}%)" if prev_vd else "—"
        lines.append(
            f"| `tagrag_{ver}` | {cum_chunks} (+{chunks_in_round}) | {c['Vo']:,} | {c['Eo']:,} | "
            f"{c['Vd']:,} | {c['Ed']:,} | {lvl_str} | "
            f"{'YES' if m['dag_verification']['is_valid_dag'] else 'NO'} | "
            f"{m['dag_verification']['multi_parent_nodes']:,} ({100*m['dag_verification']['multi_parent_ratio']:.1f}%) | "
            f"{f'{elapsed:,.1f}' if elapsed is not None else 'N/A'} | "
            f"{f'{calls:,}' if calls is not None else 'N/A'} | {reuse_str} |"
        )
        prev_vd = c["Vd"]

    if v3:
        si = v3["semantic_inheritance"]
        lines.extend([
            "",
            "## 2. Đánh giá Kế thừa Ngữ nghĩa (Semantic Inheritance Cosine Similarity — `BAAI/bge-m3`, `tagrag_v3`)",
            "",
            "| Cặp quan hệ / Tầng | Số lượng | Mean Cosine | Std | Median | P10 | P90 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for k, d in si["by_edge_layer"].items():
            lines.append(
                f"| Edge `{k}` | {d['count']:,} | **{d['mean']:.4f}** | {d['std']:.4f} | "
                f"{d['median']:.4f} | {d['p10']:.4f} | {d['p90']:.4f} |"
            )
        ae = si["all_edges"]
        lines.append(
            f"| **All Parent→Child Edges** | {ae['count']:,} | **{ae['mean']:.4f}** | {ae['std']:.4f} | "
            f"{ae['median']:.4f} | {ae['p10']:.4f} | {ae['p90']:.4f} |"
        )
        rb = si["random_non_edge_baseline"]
        lines.append(
            f"| Random Non-Edge Baseline (`seed=42`) | {rb['count']:,} | {rb['mean']:.4f} | {rb['std']:.4f} | "
            f"{rb['median']:.4f} | {rb['p10']:.4f} | {rb['p90']:.4f} |"
        )
        lines.append(
            f"\n> **Chênh lệch Kế thừa Ngữ nghĩa (All Edges − Random Baseline):** "
            f"`+{si['edge_minus_random_mean_delta']:.4f}` cosine similarity.\n"
        )
        lines.extend([
            "### Độ tương đồng từ Gốc L0 xuống các tầng sâu (`root_to_layer`)",
            "",
            "| Khoảng cách từ Root | Số Domain | Mean Cosine | Median |",
            "|---|---:|---:|---:|",
        ])
        for k, d in si["root_to_layer"].items():
            lines.append(f"| `{k}` | {d['count']:,} | {d['mean']:.4f} | {d['median']:.4f} |")

        ocr = v3["ocr_merge_audit"]
        cyc = v3["cycle_prevention_audit"]
        lines.extend([
            "",
            "## 3. Kiểm toán OCR-Aware Merging & Cycle Prevention (`tagrag_v3`)",
            "",
            f"- **OCR Merges tổng cộng:** `{ocr['total_events']}` sự kiện (`{ocr['unique_rules']}` quy tắc duy nhất) — "
            f"theo loại: `{ocr['by_kind']}`, theo nhóm: `{ocr['by_bucket']}`.",
            f"- **Quy tắc khác biệt dấu thanh / chính tả (`diacritic_or_tone_diff`):** `{ocr['unique_diacritic_or_tone_rules_count']}` quy tắc duy nhất:",
            "",
            "| Kind | From (Merged Variant) | To (Canonical) | Count |",
            "|---|---|---|---:|",
        ])
        for rule in ocr["diacritic_or_tone_rules"]:
            lines.append(f"| `{rule['kind']}` | `{rule['from']}` | `{rule['to']}` | {rule['count']} |")

        lines.extend([
            "",
            f"- **Cycles Prevented tổng cộng:** `{cyc['total_events']}` cạnh ngược bị chặn "
            f"(`{cyc['unique_blocked_pairs']}` cặp `(parent, child)` duy nhất). Top 10 cặp bị chặn nhiều nhất:",
            "",
            "| Parent (Blocked) | Child | Count | Sample Object Tags |",
            "|---|---|---:|---|",
        ])
        for item in cyc["top_blocked_pairs"][:10]:
            objs = ", ".join(item["sample_objects"])
            lines.append(f"| `{item['parent']}` | `{item['child']}` | {item['count']} | {objs} |")

        deg = v3["degree_stats"]
        lines.extend([
            "",
            "## 4. Top Hub Domains & Độ dài Tóm tắt (`tagrag_v3`)",
            "",
            f"- **Summary word count ({v3['summary_word_counts']['count']:,} nodes):** mean `{v3['summary_word_counts']['mean']}` words "
            f"(median `{v3['summary_word_counts']['median']}`, min/max `{v3['summary_word_counts']['min']:.0f}`–`{v3['summary_word_counts']['max']:.0f}`, "
            f"p10/p90 `{v3['summary_word_counts']['p10']}`–`{v3['summary_word_counts']['p90']}`).",
            f"- **Top 5 L1/L2 Out-Degree Hubs (excl. Root):** "
            + ", ".join(f"`{h['domain']}` (L{h['level']}, out={h['out_degree']})" for h in deg["top_out_hubs_excl_root"][:5]),
            f"- **Top 5 Object-Rich Domains:** "
            + ", ".join(f"`{h['domain']}` (L{h['level']}, |Vo|={h['num_objects']})" for h in deg["top_object_domains"][:5]),
            "",
            "## 5. Minh họa Subgraph Tiêu biểu (`tagrag_v3`)",
            "",
            "Xem thêm sơ đồ vector tại `outputs/graph/dag_sample.svg`.",
            "",
            mermaid_block,
            "",
        ])

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze TagRAG v1-v3 Graph Artifacts (Pure Stdlib).")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--build-metrics", type=Path, default=Path("outputs/graph/tagrag_build_metrics.json"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs/graph"))
    args = parser.parse_args()

    args.outputs_dir.mkdir(parents=True, exist_ok=True)
    build_metrics = None
    if args.build_metrics.exists():
        build_metrics = json.loads(args.build_metrics.read_text(encoding="utf-8"))

    versions_metrics: dict[str, dict[str, Any]] = {}
    v3_graph: dict[str, Any] | None = None

    for ver in ["v1", "v2", "v3"]:
        v_dir = args.artifacts_dir / f"tagrag_{ver}"
        if not v_dir.exists():
            print(f"[WARN] Missing {v_dir}, skipping.", flush=True)
            continue
        metrics, graph = analyze_version(ver, v_dir, rng_seed=42)
        versions_metrics[ver] = metrics
        if ver == "v3":
            v3_graph = graph
        print(
            f"[analyze_graph] {ver}: Vd={metrics['counts']['Vd']}, Ed={metrics['counts']['Ed']}, "
            f"Vo={metrics['counts']['Vo']}, valid_dag={metrics['dag_verification']['is_valid_dag']}, "
            f"edge_cos={metrics['semantic_inheritance']['all_edges']['mean']} vs "
            f"rand={metrics['semantic_inheritance']['random_non_edge_baseline']['mean']}",
            flush=True,
        )

    if not versions_metrics:
        raise FileNotFoundError(f"No tagrag_v1/v2/v3 directories found inside {args.artifacts_dir}")

    # Incremental summary cross-check
    incremental_summary: dict[str, Any] = {}
    if build_metrics:
        rounds = {r["round"]: r for r in build_metrics.get("rounds", [])}
        v1_vd = versions_metrics.get("v1", {}).get("counts", {}).get("Vd")
        v2_vd = versions_metrics.get("v2", {}).get("counts", {}).get("Vd")
        if "v2_add_vpo02" in rounds and v1_vd:
            u2 = rounds["v2_add_vpo02"]["fusion_counts"]["unchanged_domains_skipped"]
            incremental_summary["v2_reuse_rate"] = round(u2 / v1_vd, 4)
            incremental_summary["v2_unchanged_skipped"] = u2
            incremental_summary["v1_prev_vd"] = v1_vd
        if "v3_add_vpo03" in rounds and v2_vd:
            u3 = rounds["v3_add_vpo03"]["fusion_counts"]["unchanged_domains_skipped"]
            incremental_summary["v3_reuse_rate"] = round(u3 / v2_vd, 4)
            incremental_summary["v3_unchanged_skipped"] = u3
            incremental_summary["v2_prev_vd"] = v2_vd

    mermaid_block = ""
    if v3_graph is not None and "v3" in versions_metrics:
        subtree = _pick_representative_subtree(v3_graph)
        render_dag_svg(subtree, args.outputs_dir / "dag_sample.svg", versions_metrics["v3"])
        mermaid_block = render_mermaid_subgraph(subtree)

    out_json = {
        "versions": versions_metrics,
        "incremental_summary": incremental_summary,
        "build_metrics_summary": {
            "total_elapsed_sec": build_metrics.get("total_elapsed_sec") if build_metrics else None,
            "total_llm_calls": build_metrics.get("total_llm_calls") if build_metrics else None,
        },
    }
    (args.outputs_dir / "graph_metrics.json").write_text(
        json.dumps(out_json, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    report_md = build_markdown_report(versions_metrics, build_metrics, mermaid_block)
    (args.outputs_dir / "graph_analysis_report.md").write_text(report_md, encoding="utf-8")
    print(f"[analyze_graph] Saved graph_metrics.json, graph_analysis_report.md, dag_sample.svg to {args.outputs_dir}", flush=True)


if __name__ == "__main__":
    main()
