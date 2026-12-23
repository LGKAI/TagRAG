#!/usr/bin/env python3
"""TagRAG Stage 1 Builder: Object Tag Extraction, DAG Domain Tag Chains,
Topological Knowledge Fusion, Vector Indexing (nano-vectordb), and
3-Round Incremental Insertion with checkpoint/resume support.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

# Allow running both as `python src/stage1_tagrag_builder.py` and `python -m src.stage1_tagrag_builder`
sys.path.insert(0, str(Path(__file__).resolve().parent))

from llm_client import MockLLMClient, OpenAICompatibleClient, load_config  # noqa: E402
from prompts_vi import (  # noqa: E402
    COMPLETION_DELIM,
    EXPLANATION_DELIM,
    INFERENCE_DELIM,
    PROMPT_DOMAIN_KNOWLEDGE_FUSION,
    PROMPT_DOMAIN_TAG_CHAIN,
    PROMPT_INCREMENTAL_RESUMMARIZE,
    PROMPT_OBJECT_TAG_EXTRACTION,
    RECORD_DELIM,
    TUPLE_DELIM,
)


# ---------------------------------------------------------------------------
# Normalization & OCR-Aware Merging Utilities
# ---------------------------------------------------------------------------

def normalize_tag_name(name: str) -> str:
    """Normalize Unicode NFC, strip surrounding quotes/punct, collapse spaces, uppercase."""
    s = unicodedata.normalize("NFC", name).strip()
    s = s.strip("\"'“”‘’()[]<>.,;:-–—")
    s = re.sub(r"\s+", " ", s).strip()
    return s.upper()


def vietnamese_ascii_skeleton(name: str) -> str:
    """Strip Vietnamese diacritics and map Đ->D to detect OCR tone-mark variants."""
    s = normalize_tag_name(name)
    s = s.replace("Đ", "D").replace("đ", "d")
    nfd = unicodedata.normalize("NFD", s)
    stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    stripped = re.sub(r"[^A-Z0-9]+", " ", stripped).strip()
    return stripped


def is_eligible_for_ocr_merge(name: str) -> bool:
    """Only merge multi-word / >=8-char names to avoid colliding distinct short words (e.g. TỪ vs TỰ)."""
    skel = vietnamese_ascii_skeleton(name)
    return len(skel.split()) >= 2 and len(skel) >= 8


# ---------------------------------------------------------------------------
# Checkpoint Helpers (JSONL append-friendly)
# ---------------------------------------------------------------------------

def load_jsonl_map(path: Path, key_field: str) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        out[rec[key_field]] = rec
    return out


def append_jsonl_records(path: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Parsers for Appendix C LLM Outputs
# ---------------------------------------------------------------------------

def parse_object_extraction(raw: str) -> tuple[list[dict[str, str]], list[dict[str, str]], bool]:
    """Parse keyword & relationship tuples from LLM output. Returns (tags, rels, had_parse_ok)."""
    cleaned = raw.split(COMPLETION_DELIM)[0].strip()
    if not cleaned:
        return [], [], False

    records = [r.strip() for r in re.split(r"##|\n(?=\s*\(?\"(?:keyword|relationship)\")", cleaned) if r.strip()]
    tags: list[dict[str, str]] = []
    rels: list[dict[str, str]] = []

    for rec in records:
        rec_s = rec.strip().strip("()")
        parts = [p.strip().strip('"').strip("'") for p in rec_s.split(TUPLE_DELIM)]
        if len(parts) < 4:
            continue
        kind = parts[0].lower()
        if "keyword" in kind:
            name = normalize_tag_name(parts[1])
            kw_type = normalize_tag_name(parts[2]) or "KHÁI NIỆM"
            desc = parts[3].strip()
            if name and desc:
                tags.append({"name": name, "type": kw_type, "description": desc})
        elif "relationship" in kind or "relation" in kind:
            src = normalize_tag_name(parts[1])
            tgt = normalize_tag_name(parts[2])
            desc = parts[3].strip()
            if src and tgt and src != tgt and desc:
                rels.append({"source": src, "target": tgt, "description": desc})

    return tags, rels, len(tags) > 0


def parse_domain_chain(
    raw: str,
    root_name: str,
    root_desc: str,
) -> tuple[list[dict[str, str]], str, bool]:
    """Parse '<DOM><:><DESC><->...<|><REL_DESC>' anchored at root_name."""
    cleaned = raw.split(COMPLETION_DELIM)[0].strip()
    if not cleaned:
        return [{"name": root_name, "description": root_desc}], "", False

    if TUPLE_DELIM in cleaned:
        chain_part, rel_desc = cleaned.split(TUPLE_DELIM, 1)
    else:
        chain_part, rel_desc = cleaned, ""

    nodes: list[dict[str, str]] = []
    for seg in chain_part.split(INFERENCE_DELIM):
        seg = seg.strip()
        if not seg:
            continue
        if EXPLANATION_DELIM in seg:
            dname, ddesc = seg.split(EXPLANATION_DELIM, 1)
        else:
            dname, ddesc = seg, ""
        dname_norm = normalize_tag_name(dname)
        if not dname_norm:
            continue
        nodes.append({"name": dname_norm, "description": ddesc.strip()})

    if not nodes:
        return [{"name": root_name, "description": root_desc}], rel_desc.strip(), False

    # Force root anchor at index 0
    root_norm = normalize_tag_name(root_name)
    if nodes[0]["name"] != root_norm and vietnamese_ascii_skeleton(nodes[0]["name"]) != vietnamese_ascii_skeleton(root_norm):
        nodes.insert(0, {"name": root_norm, "description": root_desc})
    else:
        nodes[0]["name"] = root_norm
        if not nodes[0]["description"]:
            nodes[0]["description"] = root_desc

    # Deduplicate immediate or repeated nodes inside the same raw chain
    deduped: list[dict[str, str]] = []
    seen = set()
    for n in nodes:
        if n["name"] not in seen:
            seen.add(n["name"])
            deduped.append(n)

    return deduped, rel_desc.strip(), len(deduped) >= 2


# ---------------------------------------------------------------------------
# DAG Operations (Algorithm 1 + Cycle Prevention + Topological Sort)
# ---------------------------------------------------------------------------

def is_reachable(children_map: dict[str, list[str]], start: str, target: str) -> bool:
    """BFS check whether `target` is reachable from `start` in directed graph."""
    if start == target:
        return True
    visited = {start}
    q = deque([start])
    while q:
        cur = q.popleft()
        for nxt in children_map.get(cur, []):
            if nxt == target:
                return True
            if nxt not in visited:
                visited.add(nxt)
                q.append(nxt)
    return False


def topological_order(nodes: list[str], children_map: dict[str, list[str]], root: str) -> list[str]:
    """Kahn's topological sort prioritizing root first (valid for any DAG)."""
    indeg: dict[str, int] = {n: 0 for n in nodes}
    for u, nbrs in children_map.items():
        if u not in indeg:
            continue
        for v in nbrs:
            if v in indeg:
                indeg[v] += 1

    # Seed queue with root if 0 indeg, then remaining 0-indeg nodes
    zeros = [n for n in nodes if indeg[n] == 0]
    if root in zeros:
        zeros.remove(root)
        zeros.insert(0, root)
    q = deque(zeros)
    order: list[str] = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in children_map.get(u, []):
            if v in indeg:
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)

    # Fallback append if any disconnected components remained (should not happen in DAG)
    if len(order) < len(nodes):
        seen = set(order)
        for n in nodes:
            if n not in seen:
                order.append(n)
    return order


def topological_layers(nodes: list[str], children_map: dict[str, list[str]], root: str) -> list[list[str]]:
    """Group DAG nodes into topological waves so every node in layer L depends only on layers < L."""
    indeg: dict[str, int] = {n: 0 for n in nodes}
    for u, nbrs in children_map.items():
        if u not in indeg:
            continue
        for v in nbrs:
            if v in indeg:
                indeg[v] += 1

    zeros = [n for n in nodes if indeg[n] == 0]
    if root in zeros:
        zeros.remove(root)
        zeros.insert(0, root)

    layers: list[list[str]] = []
    seen: set[str] = set()
    frontier = zeros
    while frontier:
        layers.append(frontier)
        seen.update(frontier)
        next_frontier: list[str] = []
        for u in frontier:
            for v in children_map.get(u, []):
                if v in indeg:
                    indeg[v] -= 1
                    if indeg[v] == 0 and v not in seen:
                        next_frontier.append(v)
        frontier = next_frontier

    if len(seen) < len(nodes):
        rem = [n for n in nodes if n not in seen]
        if rem:
            layers.append(rem)
    return layers


def verify_dag_acyclic(nodes: list[str], children_map: dict[str, list[str]]) -> bool:
    """Return True iff graph contains 0 directed cycles."""
    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done

    def _dfs(u: str) -> bool:
        state[u] = 1
        for v in children_map.get(u, []):
            st = state.get(v, 0)
            if st == 1:
                return False
            if st == 0 and not _dfs(v):
                return False
        state[u] = 2
        return True

    for n in nodes:
        if state.get(n, 0) == 0:
            if not _dfs(n):
                return False
    return True


# ---------------------------------------------------------------------------
# TagRAG Knowledge Graph Container & Incremental Builder
# ---------------------------------------------------------------------------

class TagRAGGraphBuilder:
    """Maintains persistent TagRAG graph state across rounds & incremental updates."""

    def __init__(self, cfg: dict[str, Any], llm_client: Any, checkpoint_dir: Path) -> None:
        self.cfg = cfg
        self.llm = llm_client
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        rag_cfg = cfg["rag"]
        self.root_name = normalize_tag_name(rag_cfg["root_domain_name"])
        self.root_desc = rag_cfg["root_domain_description"]
        self.max_tags_per_chunk = int(rag_cfg.get("max_tags_per_chunk", 8))

        # Persistent Graph State: G = (Vo, Eo, Vd, Ed, Eod)
        self.vo: dict[str, dict[str, Any]] = {}  # name -> {name, type, descriptions:[], chunk_ids:[], freq:int}
        self.eo: dict[tuple[str, str], list[str]] = defaultdict(list)
        self.vd: dict[str, dict[str, Any]] = {
            self.root_name: {"name": self.root_name, "descriptions": [self.root_desc], "level": 0}
        }
        self.children_map: dict[str, list[str]] = defaultdict(list)
        self.parents_map: dict[str, list[str]] = defaultdict(list)
        self.eod: dict[str, dict[str, Any]] = {}  # obj_name -> {domain, rel_descriptions:[], chain:[]}

        # Canonical skeleton -> canonical name mapping for OCR-aware normalization
        self.obj_skeleton_map: dict[str, str] = {}
        self.dom_skeleton_map: dict[str, str] = {}
        if is_eligible_for_ocr_merge(self.root_name):
            self.dom_skeleton_map[vietnamese_ascii_skeleton(self.root_name)] = self.root_name

        # Knowledge fusion state
        self.domain_summaries: dict[str, str] = {}
        self.domain_knowledge_hashes: dict[str, str] = {}

        # Audit logs
        self.ocr_merges: list[dict[str, str]] = []
        self.cycles_prevented: list[dict[str, str]] = []
        self.parse_success_chunks = 0
        self.parse_error_chunks = 0

    def _canonicalize_object_name(self, raw_name: str) -> str:
        norm = normalize_tag_name(raw_name)
        if not norm:
            return norm
        if is_eligible_for_ocr_merge(norm):
            skel = vietnamese_ascii_skeleton(norm)
            if skel in self.obj_skeleton_map:
                canon = self.obj_skeleton_map[skel]
                if canon != norm:
                    self.ocr_merges.append({"kind": "object", "from": norm, "to": canon, "skeleton": skel})
                return canon
            self.obj_skeleton_map[skel] = norm
        return norm

    def _canonicalize_domain_name(self, raw_name: str) -> str:
        norm = normalize_tag_name(raw_name)
        if not norm:
            return norm
        if is_eligible_for_ocr_merge(norm):
            skel = vietnamese_ascii_skeleton(norm)
            if skel in self.dom_skeleton_map:
                canon = self.dom_skeleton_map[skel]
                if canon != norm:
                    self.ocr_merges.append({"kind": "domain", "from": norm, "to": canon, "skeleton": skel})
                return canon
            self.dom_skeleton_map[skel] = norm
        return norm

    def process_round(
        self,
        round_name: str,
        chunks: list[dict[str, Any]],
        out_dir: Path,
        skip_embed: bool = False,
    ) -> dict[str, Any]:
        """Run extraction -> OCR merge -> DAG chains -> Knowledge Fusion -> VectorDB for a round."""
        t_round0 = time.perf_counter()
        self.llm.reset_stats()
        out_dir.mkdir(parents=True, exist_ok=True)

        prev_obj_hashes = {
            k: hashlib.md5("||".join(v["descriptions"]).encode("utf-8")).hexdigest()
            for k, v in self.vo.items()
        }

        # ------------------------------------------------------------------
        # Step 1: Object Tag Keyword Extraction (with chunk checkpointing)
        # ------------------------------------------------------------------
        ext_ckpt_path = self.checkpoint_dir / "extracted_chunks.jsonl"
        ext_ckpt = load_jsonl_map(ext_ckpt_path, "chunk_id")

        pending_chunks = [c for c in chunks if c["chunk_id"] not in ext_ckpt]
        if pending_chunks:
            prompts = [
                PROMPT_OBJECT_TAG_EXTRACTION.format(
                    max_tags=self.max_tags_per_chunk,
                    tuple_delimiter=TUPLE_DELIM,
                    record_delimiter=RECORD_DELIM,
                    completion_delimiter=COMPLETION_DELIM,
                    input_text=c["text"],
                )
                for c in pending_chunks
            ]
            # Process in batches of 16 so checkpoints flush frequently
            for bstart in range(0, len(pending_chunks), 16):
                b_chunks = pending_chunks[bstart:bstart + 16]
                b_prompts = prompts[bstart:bstart + 16]
                b_outputs = self.llm.batch_complete(b_prompts, max_tokens=768)
                new_records = []
                for c, raw_out in zip(b_chunks, b_outputs):
                    tags, rels, ok = parse_object_extraction(raw_out)
                    rec = {
                        "chunk_id": c["chunk_id"],
                        "book_id": c["book_id"],
                        "tags": tags,
                        "rels": rels,
                        "parse_ok": ok,
                    }
                    ext_ckpt[c["chunk_id"]] = rec
                    new_records.append(rec)
                append_jsonl_records(ext_ckpt_path, new_records)
                print(
                    f"[{round_name}] Step 1 extraction: {min(bstart + 16, len(pending_chunks))}/{len(pending_chunks)} chunks ({time.perf_counter() - t_round0:.1f}s)",
                    flush=True,
                )

        # Aggregate chunk extractions from this round into Vo, Eo
        round_new_objects: list[str] = []
        round_touched_objects: set[str] = set()
        for c in chunks:
            rec = ext_ckpt[c["chunk_id"]]
            if rec.get("parse_ok"):
                self.parse_success_chunks += 1
            else:
                self.parse_error_chunks += 1

            local_name_map: dict[str, str] = {}
            for t in rec.get("tags", []):
                canon = self._canonicalize_object_name(t["name"])
                local_name_map[t["name"]] = canon
                if canon not in self.vo:
                    self.vo[canon] = {
                        "name": canon,
                        "type": t.get("type", "KHÁI NIỆM"),
                        "descriptions": [],
                        "chunk_ids": [],
                        "freq": 0,
                    }
                    round_new_objects.append(canon)
                entry = self.vo[canon]
                entry["freq"] += 1
                if c["chunk_id"] not in entry["chunk_ids"]:
                    entry["chunk_ids"].append(c["chunk_id"])
                desc = t.get("description", "").strip()
                if desc and desc not in entry["descriptions"]:
                    entry["descriptions"].append(desc)
                round_touched_objects.add(canon)

            for r in rec.get("rels", []):
                src = local_name_map.get(r["source"]) or self._canonicalize_object_name(r["source"])
                tgt = local_name_map.get(r["target"]) or self._canonicalize_object_name(r["target"])
                if src and tgt and src != tgt:
                    rdesc = r.get("description", "").strip()
                    if rdesc and rdesc not in self.eo[(src, tgt)]:
                        self.eo[(src, tgt)].append(rdesc)

        # ------------------------------------------------------------------
        # Step 2: Domain Tag Chain Organization & Algorithm 1 DAG Merge
        # ------------------------------------------------------------------
        chain_ckpt_path = self.checkpoint_dir / "tag_chains.jsonl"
        chain_ckpt = load_jsonl_map(chain_ckpt_path, "object_name")

        objects_needing_chains = [
            name for name in self.vo
            if name not in self.eod and name not in chain_ckpt
        ]
        if objects_needing_chains:
            c_prompts = [
                PROMPT_DOMAIN_TAG_CHAIN.format(
                    explanation_delimiter=EXPLANATION_DELIM,
                    inference_delimiter=INFERENCE_DELIM,
                    tuple_delimiter=TUPLE_DELIM,
                    completion_delimiter=COMPLETION_DELIM,
                    domain_tag_name=self.root_name,
                    domain_tag_description=self.root_desc,
                    object_tag_name=name,
                    object_tag_description=" ".join(self.vo[name]["descriptions"][:3]),
                )
                for name in objects_needing_chains
            ]
            for bstart in range(0, len(objects_needing_chains), 16):
                b_names = objects_needing_chains[bstart:bstart + 16]
                b_prompts = c_prompts[bstart:bstart + 16]
                b_outputs = self.llm.batch_complete(b_prompts, max_tokens=384)
                new_recs = []
                for obj_name, raw_out in zip(b_names, b_outputs):
                    chain_nodes, rel_desc, ok = parse_domain_chain(raw_out, self.root_name, self.root_desc)
                    rec = {
                        "object_name": obj_name,
                        "chain_nodes": chain_nodes,
                        "rel_desc": rel_desc,
                        "parse_ok": ok,
                    }
                    chain_ckpt[obj_name] = rec
                    new_recs.append(rec)
                append_jsonl_records(chain_ckpt_path, new_recs)
                print(
                    f"[{round_name}] Step 2 chains: {min(bstart + 16, len(objects_needing_chains))}/{len(objects_needing_chains)} objects ({time.perf_counter() - t_round0:.1f}s)",
                    flush=True,
                )

        # Mount all unmounted object chains into DAG via Algorithm 1 + Cycle Check
        newly_created_domains: set[str] = set()
        touched_domains: set[str] = set()
        for obj_name in list(self.vo.keys()):
            obj_hash = hashlib.md5("||".join(self.vo[obj_name]["descriptions"]).encode("utf-8")).hexdigest()
            obj_changed = obj_hash != prev_obj_hashes.get(obj_name)

            if obj_name not in self.eod:
                rec = chain_ckpt.get(obj_name)
                if not rec:
                    continue
                raw_chain = rec["chain_nodes"]
                canon_chain: list[str] = []
                for idx_lvl, dn in enumerate(raw_chain):
                    dname = self.root_name if idx_lvl == 0 else self._canonicalize_domain_name(dn["name"])
                    if not dname:
                        continue
                    if dname not in self.vd:
                        self.vd[dname] = {
                            "name": dname,
                            "descriptions": [],
                            "level": idx_lvl,
                        }
                        newly_created_domains.add(dname)
                    ddesc = dn.get("description", "").strip()
                    if ddesc and ddesc not in self.vd[dname]["descriptions"]:
                        self.vd[dname]["descriptions"].append(ddesc)
                    if not canon_chain or canon_chain[-1] != dname:
                        canon_chain.append(dname)

                # Algorithm 1: insert parent -> child edges with explicit cycle prevention
                effective_chain = [canon_chain[0]] if canon_chain else [self.root_name]
                for j in range(1, len(canon_chain)):
                    p_node = effective_chain[-1]
                    c_node = canon_chain[j]
                    if p_node == c_node or is_reachable(self.children_map, c_node, p_node):
                        self.cycles_prevented.append({
                            "object": obj_name,
                            "parent": p_node,
                            "child": c_node,
                        })
                        continue
                    if c_node not in self.children_map[p_node]:
                        self.children_map[p_node].append(c_node)
                        self.parents_map[c_node].append(p_node)
                    # Update shortest depth estimate
                    self.vd[c_node]["level"] = min(self.vd[c_node]["level"], self.vd[p_node]["level"] + 1)
                    effective_chain.append(c_node)

                leaf_domain = effective_chain[-1]
                self.eod[obj_name] = {
                    "domain": leaf_domain,
                    "rel_descriptions": [rec["rel_desc"]] if rec.get("rel_desc") else [],
                    "chain": effective_chain,
                }
                for dn in effective_chain:
                    touched_domains.add(dn)
            elif obj_changed:
                # Existing object gained new descriptions in incremental round -> mark its domain touched
                leaf_domain = self.eod[obj_name]["domain"]
                touched_domains.add(leaf_domain)

        # Build reverse map domain -> linked object tags
        dom_to_objs: dict[str, list[str]] = defaultdict(list)
        for obj_name, link in self.eod.items():
            dom_to_objs[link["domain"]].append(obj_name)

        # ------------------------------------------------------------------
        # Step 3: Layer-Parallel Knowledge Fusion & Incremental Re-Summarization
        # ------------------------------------------------------------------
        fusion_ckpt_path = self.checkpoint_dir / f"domain_summaries_{round_name}.jsonl"
        fusion_ckpt = load_jsonl_map(fusion_ckpt_path, "domain_name")

        topo_layers = topological_layers(list(self.vd.keys()), self.children_map, self.root_name)
        new_domains_fused = 0
        existing_domains_resummarized = 0
        unchanged_domains_skipped = 0

        for layer_idx, layer_nodes in enumerate(topo_layers):
            pending_layer: list[tuple[str, str, bool, str]] = []

            for dname in layer_nodes:
                linked_objs = sorted(dom_to_objs.get(dname, []))
                # Compute deterministic content hash for this domain's neighborhood + descriptions
                sig_payload = json.dumps({
                    "dom_descs": self.vd[dname]["descriptions"],
                    "objs": {o: self.vo[o]["descriptions"] for o in linked_objs},
                }, ensure_ascii=False, sort_keys=True)
                khash = hashlib.md5(sig_payload.encode("utf-8")).hexdigest()

                had_prev = dname in self.domain_summaries
                prev_hash = self.domain_knowledge_hashes.get(dname)

                if had_prev and prev_hash == khash:
                    unchanged_domains_skipped += 1
                    continue

                # Check checkpoint for this exact round & hash
                if dname in fusion_ckpt and fusion_ckpt[dname].get("khash") == khash:
                    self.domain_summaries[dname] = fusion_ckpt[dname]["summary"]
                    self.domain_knowledge_hashes[dname] = khash
                    if had_prev:
                        existing_domains_resummarized += 1
                    else:
                        new_domains_fused += 1
                    continue

                # Gather parent summaries for {chain_summary} (already completed in earlier layers)
                parent_names = self.parents_map.get(dname, [])
                parent_summaries = [
                    f"- {p}: {self.domain_summaries[p][:500]}"
                    for p in parent_names
                    if p in self.domain_summaries
                ]
                chain_summary_text = "\n".join(parent_summaries) if parent_summaries else self.root_desc

                # Chain description string
                chain_nodes_str = " -> ".join(
                    f"{p} ({' '.join(self.vd[p]['descriptions'][:1])})"
                    for p in (parent_names + [dname])
                )

                # Linked object tags & relationships (cap cleanly to avoid blowing small LLM context)
                obj_lines = []
                rel_lines = []
                obj_set = set(linked_objs)
                for oname in linked_objs[:25]:
                    odesc = " ".join(self.vo[oname]["descriptions"][:2])
                    obj_lines.append(f"- {oname} [{self.vo[oname]['type']}]: {odesc}")
                    for rdesc in self.eod[oname].get("rel_descriptions", []):
                        if rdesc:
                            rel_lines.append(f"- {oname} -> {dname}: {rdesc}")
                for (s_obj, t_obj), rdescs in self.eo.items():
                    if s_obj in obj_set or t_obj in obj_set:
                        for rd in rdescs[:1]:
                            rel_lines.append(f"- {s_obj} -> {t_obj}: {rd}")
                    if len(rel_lines) >= 35:
                        break

                fusion_prompt = PROMPT_DOMAIN_KNOWLEDGE_FUSION.format(
                    domain_tag_chain=chain_nodes_str,
                    chain_summary=chain_summary_text,
                    object_tags="\n".join(obj_lines) if obj_lines else "(Không có object tag trực tiếp; kế thừa từ cấp trên)",
                    relationships="\n".join(rel_lines[:35]) if rel_lines else "(Không có quan hệ phụ thêm)",
                )
                pending_layer.append((dname, khash, had_prev, fusion_prompt))

            for bstart in range(0, len(pending_layer), 16):
                batch = pending_layer[bstart:bstart + 16]
                fresh_list = self.llm.batch_complete([x[3] for x in batch], max_tokens=384)

                resum_indices: list[int] = []
                resum_prompts: list[str] = []
                for idx_b, ((dname, _, had_prev, _), fresh_summary) in enumerate(zip(batch, fresh_list)):
                    if had_prev:
                        resum_indices.append(idx_b)
                        resum_prompts.append(PROMPT_INCREMENTAL_RESUMMARIZE.format(
                            domain_name=dname,
                            old_summary=self.domain_summaries[dname],
                            new_summary=fresh_summary,
                        ))

                final_list = list(fresh_list)
                if resum_prompts:
                    resum_list = self.llm.batch_complete(resum_prompts, max_tokens=384)
                    for idx_b, rsum in zip(resum_indices, resum_list):
                        final_list[idx_b] = rsum

                new_fusion_recs = []
                for (dname, khash, had_prev, _), final_summary in zip(batch, final_list):
                    if had_prev:
                        existing_domains_resummarized += 1
                    else:
                        new_domains_fused += 1
                    self.domain_summaries[dname] = final_summary
                    self.domain_knowledge_hashes[dname] = khash
                    new_fusion_recs.append({
                        "domain_name": dname,
                        "khash": khash,
                        "summary": final_summary,
                    })
                append_jsonl_records(fusion_ckpt_path, new_fusion_recs)

            print(
                f"[{round_name}] Step 3 fusion layer {layer_idx + 1}/{len(topo_layers)}: "
                f"{len(layer_nodes)} nodes ({len(pending_layer)} fused, {time.perf_counter() - t_round0:.1f}s)",
                flush=True,
            )

        # ------------------------------------------------------------------
        # Step 4: Save Graph Snapshot & Vector DB (nano-vectordb)
        # ------------------------------------------------------------------
        is_dag = verify_dag_acyclic(list(self.vd.keys()), self.children_map)
        self._save_snapshot(out_dir, dom_to_objs, skip_embed=skip_embed)

        dt_round = round(time.perf_counter() - t_round0, 3)
        llm_stats = self.llm.get_stats()
        return {
            "round": round_name,
            "num_chunks_in_round": len(chunks),
            "elapsed_sec": dt_round,
            "llm_stats": llm_stats,
            "graph_counts": {
                "Vo": len(self.vo),
                "Eo": sum(len(v) for v in self.eo.values()),
                "Vd": len(self.vd),
                "Ed": sum(len(v) for v in self.children_map.values()),
                "Eod": len(self.eod),
                "max_dag_depth": max((v["level"] for v in self.vd.values()), default=0),
                "is_valid_dag": is_dag,
            },
            "improvements": {
                "ocr_merges_total": len(self.ocr_merges),
                "cycles_prevented_total": len(self.cycles_prevented),
            },
            "fusion_counts": {
                "new_domains_fused": new_domains_fused,
                "existing_domains_resummarized": existing_domains_resummarized,
                "unchanged_domains_skipped": unchanged_domains_skipped,
            },
            "parse_quality": {
                "parse_success_chunks": self.parse_success_chunks,
                "parse_error_chunks": self.parse_error_chunks,
            },
            "artifacts_dir": str(out_dir),
        }

    def _save_snapshot(
        self,
        out_dir: Path,
        dom_to_objs: dict[str, list[str]],
        skip_embed: bool = False,
    ) -> None:
        graph_payload = {
            "root_domain": self.root_name,
            "Vo": self.vo,
            "Eo": [
                {"source": s, "target": t, "descriptions": descs}
                for (s, t), descs in self.eo.items()
            ],
            "Vd": self.vd,
            "Ed_children": dict(self.children_map),
            "Ed_parents": dict(self.parents_map),
            "Eod": self.eod,
            "domain_to_objects": dict(dom_to_objs),
            "ocr_merges": self.ocr_merges,
            "cycles_prevented": self.cycles_prevented,
        }
        (out_dir / "graph.json").write_text(
            json.dumps(graph_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (out_dir / "domain_summaries.json").write_text(
            json.dumps(self.domain_summaries, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        if skip_embed:
            return

        # Lazy import so offline --mock --skip-embed runs without torch/sentence-transformers
        import numpy as np  # type: ignore
        import torch  # type: ignore
        from nano_vectordb import NanoVectorDB  # type: ignore
        from sentence_transformers import SentenceTransformer  # type: ignore

        emb_cfg = self.cfg["embedding"]
        req_dev = emb_cfg.get("device", "cuda:1")
        if req_dev.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        elif req_dev.startswith("cuda:") and torch.cuda.device_count() <= int(req_dev.split(":")[1]):
            device = "cuda:0"
        else:
            device = req_dev

        domain_names = sorted(self.domain_summaries.keys())
        texts = [f"{dn}: {self.domain_summaries[dn]}" for dn in domain_names]
        used_device = device

        def _encode_on_device(target_device: str):
            kwargs = {"model_kwargs": {"torch_dtype": torch.float16}} if target_device.startswith("cuda") else {}
            m = SentenceTransformer(emb_cfg["model"], device=target_device, **kwargs)
            try:
                vecs = m.encode(
                    texts,
                    batch_size=int(emb_cfg.get("batch_size", 32)),
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
            finally:
                del m
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            return vecs

        try:
            vectors = _encode_on_device(device)
        except RuntimeError as exc:
            if device.startswith("cuda"):
                print(f"[WARN] Embedding on {device} failed ({exc}); falling back to CPU...", flush=True)
                used_device = "cpu"
                vectors = _encode_on_device("cpu")
            else:
                raise

        dim = int(vectors.shape[1])
        vdb = NanoVectorDB(dim, storage_file=str(out_dir / "vdb_domains.json"))
        vdb_records = [
            {
                "__id__": dn,
                "__vector__": np.asarray(vectors[i], dtype=np.float32),
                "domain_name": dn,
                "level": self.vd[dn]["level"],
                "summary": self.domain_summaries[dn],
            }
            for i, dn in enumerate(domain_names)
        ]
        vdb.upsert(vdb_records)
        vdb.save()
        print(f"[{out_dir.name}] Step 4 saved snapshot & vdb ({len(domain_names)} domains) on {used_device}", flush=True)


# ---------------------------------------------------------------------------
# Chunk Loading & CLI
# ---------------------------------------------------------------------------

def load_chunks(chunks_path: Path, max_per_book: int | None = None) -> list[dict[str, Any]]:
    chunks = [json.loads(l) for l in chunks_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if max_per_book is None:
        return chunks
    counts: dict[str, int] = Counter()
    filtered: list[dict[str, Any]] = []
    for c in chunks:
        bid = c["book_id"]
        if counts[bid] < max_per_book:
            counts[bid] += 1
            filtered.append(c)
    return filtered


def main() -> None:
    parser = argparse.ArgumentParser(description="Build TagRAG Knowledge Graph & Vector DB.")
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--chunks-file", type=Path, default=None)
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--metrics-out", type=Path, default=None)
    parser.add_argument("--mode", choices=["pilot", "incremental"], default="pilot")
    parser.add_argument("--limit", type=int, default=20, help="Chunk limit in pilot mode")
    parser.add_argument("--max-chunks-per-book", type=int, default=None, help="Optional cap per book for fast incremental tests")
    parser.add_argument("--mock", action="store_true", help="Use deterministic offline MockLLMClient")
    parser.add_argument("--skip-embed", action="store_true", help="Skip BGE-M3 embedding & nano-vectordb step")
    args = parser.parse_args()

    cfg = load_config(args.config)
    chunks_path = args.chunks_file or Path(cfg["paths"]["chunks_file"])
    artifacts_root = args.artifacts_dir or Path(cfg["paths"]["artifacts_dir"])
    outputs_root = Path(cfg["paths"]["outputs_dir"]) / "graph"
    outputs_root.mkdir(parents=True, exist_ok=True)

    llm = MockLLMClient() if args.mock else OpenAICompatibleClient(cfg["llm"])
    all_chunks = load_chunks(chunks_path, max_per_book=args.max_chunks_per_book)

    if args.mode == "pilot":
        pilot_chunks = [c for c in all_chunks if c["book_id"] == "VPO_01"][:args.limit]
        builder = TagRAGGraphBuilder(cfg, llm, checkpoint_dir=artifacts_root / "checkpoints_pilot")
        metrics = builder.process_round(
            round_name="pilot",
            chunks=pilot_chunks,
            out_dir=artifacts_root / "tagrag_pilot",
            skip_embed=args.skip_embed,
        )
        # Project runtime for full 543-chunk corpus
        total_corpus_chunks = len(load_chunks(chunks_path))
        sec_per_chunk = metrics["elapsed_sec"] / max(1, len(pilot_chunks))
        metrics["projected_full_543_hours"] = round((sec_per_chunk * total_corpus_chunks) / 3600.0, 2)

        metrics_path = args.metrics_out or (outputs_root / "tagrag_pilot_metrics.json")
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        return

    # Incremental mode: 3 sequential rounds (VPO_01 -> +VPO_02 -> +VPO_03)
    builder = TagRAGGraphBuilder(cfg, llm, checkpoint_dir=artifacts_root / "checkpoints_inc")
    rounds = [
        ("v1_vpo01", [c for c in all_chunks if c["book_id"] == "VPO_01"], artifacts_root / "tagrag_v1"),
        ("v2_add_vpo02", [c for c in all_chunks if c["book_id"] == "VPO_02"], artifacts_root / "tagrag_v2"),
        ("v3_add_vpo03", [c for c in all_chunks if c["book_id"] == "VPO_03"], artifacts_root / "tagrag_v3"),
    ]
    round_metrics: list[dict[str, Any]] = []
    for rname, rchunks, rout in rounds:
        print(f"=== Running incremental round: {rname} ({len(rchunks)} chunks) ===")
        rm = builder.process_round(rname, rchunks, rout, skip_embed=args.skip_embed)
        round_metrics.append(rm)
        print(f"Done {rname}: Vo={rm['graph_counts']['Vo']}, Vd={rm['graph_counts']['Vd']}, "
              f"calls={rm['llm_stats']['total_calls']}, time={rm['elapsed_sec']}s")

    summary = {
        "mode": "incremental",
        "model": "mock" if args.mock else cfg["llm"]["model"],
        "rounds": round_metrics,
        "total_elapsed_sec": round(sum(r["elapsed_sec"] for r in round_metrics), 3),
        "total_llm_calls": sum(r["llm_stats"]["total_calls"] for r in round_metrics),
    }
    metrics_path = args.metrics_out or (outputs_root / "tagrag_build_metrics.json")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved build metrics to:", metrics_path)


if __name__ == "__main__":
    main()
