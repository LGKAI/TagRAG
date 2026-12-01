"""Phase 1 of TagRAG: Tag Knowledge Graph Construction & Incremental Insertion.

Implements:
- Section 4.1.1: Object Tag Keyword Extraction
- Section 4.1.2 & Algorithm 1: Domain Tag Chain Organization (DAG)
- Section 4.1.3: Domain-centric Knowledge Fusion
- Section 4.1.4: Knowledge Incremental Insertion
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import networkx as nx
from tqdm import tqdm

from src.config import TagRAGConfig
from src.llm_client import BaseLLMClient, VectorStore
from src.prompts import (
    PROMPT_DOMAIN_KNOWLEDGE_FUSION,
    PROMPT_DOMAIN_TAG_CHAIN,
    PROMPT_INCREMENTAL_RESUMMARIZE,
    PROMPT_OBJECT_TAG_EXTRACTION,
    get_domain_chain_examples,
    get_object_tag_examples,
)


def normalize_tag_name(name: str) -> str:
    """Normalize a tag name while preserving Unicode characters (e.g. Vietnamese)."""
    cleaned = name.strip().strip('"').strip("'").strip("<>").strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.upper()


def chunk_text(text: str, chunk_size: int = 1200, chunk_overlap: int = 100) -> list[str]:
    """Split text into overlapping word-based chunks (approximating token chunks)."""
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_size:
        return [" ".join(words)]

    step = max(1, chunk_size - chunk_overlap)
    chunks: list[str] = []
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + chunk_size])
        chunks.append(chunk)
        if start + chunk_size >= len(words):
            break
    return chunks


class TagKnowledgeGraph:
    """Hierarchical Tag Knowledge Graph G = (V_o, E_o, V_d, E_d, E_od) + Vector Library K."""

    def __init__(self, config: TagRAGConfig) -> None:
        self.config = config
        self.root_domain = normalize_tag_name(config.root_domain_name)

        # Object Tag Knowledge Graph G_o = (V_o, E_o)
        self.object_tags: dict[str, dict[str, Any]] = {}
        self.object_edges: list[dict[str, str]] = []

        # Hierarchical Domain Tag System G_d = (V_d, E_d) as a strict DAG
        self.domain_dag: nx.DiGraph = nx.DiGraph()
        self.domain_dag.add_node(
            self.root_domain,
            descriptions=[config.root_domain_description],
        )

        # Cross-layer links E_od between V_o and V_d
        self.domain_to_objects: dict[str, set[str]] = {self.root_domain: set()}
        self.object_to_domains: dict[str, set[str]] = {}
        self.object_domain_relations: dict[str, list[str]] = {}

        # Domain-centric Knowledge Summaries & Retrieval Library K
        self.domain_summaries: dict[str, str] = {}
        self.vector_store = VectorStore()

    # ------------------------------------------------------------------
    # Helpers for descriptions & paths
    # ------------------------------------------------------------------
    def _add_or_merge_object_tag(
        self, name: str, tag_type: str, description: str
    ) -> str:
        norm = normalize_tag_name(name)
        if not norm:
            return ""
        if norm not in self.object_tags:
            self.object_tags[norm] = {
                "name": norm,
                "type": tag_type.strip() or "CONCEPT",
                "descriptions": [description.strip()] if description.strip() else [],
            }
        else:
            desc = description.strip()
            if desc and desc not in self.object_tags[norm]["descriptions"]:
                self.object_tags[norm]["descriptions"].append(desc)
        return norm

    def _add_or_merge_domain_node(self, name: str, description: str) -> str:
        norm = normalize_tag_name(name)
        if not norm:
            return ""
        if norm not in self.domain_dag:
            self.domain_dag.add_node(
                norm,
                descriptions=[description.strip()] if description.strip() else [],
            )
            self.domain_to_objects.setdefault(norm, set())
        else:
            desc = description.strip()
            existing: list[str] = self.domain_dag.nodes[norm].setdefault(
                "descriptions", []
            )
            if desc and desc not in existing:
                existing.append(desc)
        return norm

    def get_domain_description(self, domain_tag: str) -> str:
        if domain_tag not in self.domain_dag:
            return ""
        descs = self.domain_dag.nodes[domain_tag].get("descriptions", [])
        return " ".join(descs)

    def get_object_description(self, obj_tag: str) -> str:
        item = self.object_tags.get(obj_tag)
        if not item:
            return ""
        return " ".join(item.get("descriptions", []))

    def get_chain_from_root(self, domain_tag: str) -> list[str]:
        """Return a hierarchical path from root domain tag v_hat to domain_tag."""
        if domain_tag == self.root_domain:
            return [self.root_domain]
        if domain_tag not in self.domain_dag:
            return []
        try:
            return nx.shortest_path(self.domain_dag, self.root_domain, domain_tag)
        except nx.NetworkXNoPath:
            return [domain_tag]

    # ------------------------------------------------------------------
    # Parsers for Appendix C Prompt Outputs
    # ------------------------------------------------------------------
    def _parse_object_tag_output(
        self, raw_output: str
    ) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
        """Parse Prompt 1 output into (keywords, relationships)."""
        td = self.config.tuple_delimiter
        rd = self.config.record_delimiter
        cd = self.config.completion_delimiter

        cleaned = raw_output.replace(cd, "").strip()
        records = [r.strip() for r in cleaned.split(rd) if r.strip()]

        keywords: list[tuple[str, str, str]] = []
        relationships: list[tuple[str, str, str]] = []

        for rec in records:
            # Extract content inside outermost parentheses if present
            match = re.search(r"\((.*)\)", rec, flags=re.DOTALL)
            body = match.group(1) if match else rec
            parts = [p.strip().strip('"').strip("'") for p in body.split(td)]
            if len(parts) < 4:
                continue

            rec_type = parts[0].lower()
            if "keyword" in rec_type:
                keywords.append((parts[1], parts[2], td.join(parts[3:])))
            elif "relationship" in rec_type:
                relationships.append((parts[1], parts[2], td.join(parts[3:])))

        return keywords, relationships

    def _parse_domain_chain_output(
        self, raw_output: str
    ) -> tuple[list[tuple[str, str]], str]:
        """Parse Prompt 2 output into ([(domain_name, domain_desc), ...], rel_desc)."""
        td = self.config.tuple_delimiter
        cd = self.config.completion_delimiter
        ed = self.config.explanation_delimiter
        ind = self.config.inference_delimiter

        cleaned = raw_output.replace(cd, "").strip()
        if td in cleaned:
            chain_part, rel_desc = cleaned.split(td, 1)
            rel_desc = rel_desc.strip()
        else:
            chain_part = cleaned
            rel_desc = ""

        # Split domain tags along inference_delimiter (fallback to -> if LLM varied it)
        if ind in chain_part:
            raw_nodes = chain_part.split(ind)
        else:
            raw_nodes = re.split(r"\s*->\s*", chain_part)

        chain: list[tuple[str, str]] = []
        for raw_node in raw_nodes:
            node_str = raw_node.strip().strip("*").strip()
            if not node_str:
                continue
            if ed in node_str:
                d_name, d_desc = node_str.split(ed, 1)
            elif ":" in node_str:
                d_name, d_desc = node_str.split(":", 1)
            else:
                d_name, d_desc = node_str, ""
            norm_name = normalize_tag_name(d_name)
            if norm_name:
                chain.append((norm_name, d_desc.strip()))

        # Ensure the chain starts at the root domain tag v_hat
        if not chain:
            chain = [(self.root_domain, self.config.root_domain_description)]
        elif chain[0][0] != self.root_domain:
            chain.insert(0, (self.root_domain, self.config.root_domain_description))

        return chain, rel_desc

    # ------------------------------------------------------------------
    # Stage 1.1: Object Tag Keyword Extraction
    # ------------------------------------------------------------------
    def extract_object_tags(
        self,
        documents: list[str],
        llm_client: BaseLLMClient,
        show_progress: bool = True,
    ) -> tuple[set[str], list[dict[str, str]]]:
        """Extract object tags V_o and relationships E_o from documents."""
        chunks: list[str] = []
        for doc in documents:
            chunks.extend(
                chunk_text(doc, self.config.chunk_size, self.config.chunk_overlap)
            )

        examples = get_object_tag_examples(
            language=self.config.language,
            tuple_delimiter=self.config.tuple_delimiter,
            record_delimiter=self.config.record_delimiter,
            completion_delimiter=self.config.completion_delimiter,
        )

        extracted_tags: set[str] = set()
        new_edges: list[dict[str, str]] = []

        iterator = tqdm(chunks, desc="Stage 1.1 Object Tag Extraction") if show_progress else chunks
        for chunk in iterator:
            prompt = PROMPT_OBJECT_TAG_EXTRACTION.format(
                language=self.config.language,
                tuple_delimiter=self.config.tuple_delimiter,
                record_delimiter=self.config.record_delimiter,
                completion_delimiter=self.config.completion_delimiter,
                examples=examples,
                input_text=chunk,
            )
            raw = llm_client.generate(prompt)
            keywords, relationships = self._parse_object_tag_output(raw)

            for kw_name, kw_type, kw_desc in keywords:
                norm = self._add_or_merge_object_tag(kw_name, kw_type, kw_desc)
                if norm:
                    extracted_tags.add(norm)

            for src, tgt, rel_desc in relationships:
                src_n = normalize_tag_name(src)
                tgt_n = normalize_tag_name(tgt)
                if src_n in self.object_tags and tgt_n in self.object_tags and src_n != tgt_n:
                    edge = {
                        "source": src_n,
                        "target": tgt_n,
                        "description": rel_desc.strip(),
                    }
                    self.object_edges.append(edge)
                    new_edges.append(edge)

        return extracted_tags, new_edges

    # ------------------------------------------------------------------
    # Stage 1.2 & Algorithm 1: Domain Tag Chain Organization (DAG)
    # ------------------------------------------------------------------
    def merge_chains_into_dag(
        self,
        chains_with_objects: list[tuple[str, list[tuple[str, str]], str]],
    ) -> set[str]:
        """Algorithm 1: Merge domain tag chains into the DAG while guaranteeing acyclicity.

        Args:
            chains_with_objects: List of (object_tag, [(domain_name, domain_desc), ...], rel_desc).

        Returns:
            Set of domain tag names touched/affected by the merged chains.
        """
        affected_domains: set[str] = set()

        for obj_tag, chain, rel_desc in chains_with_objects:
            if not chain:
                continue

            # Ensure root node exists and merge descriptions
            prev_node = self._add_or_merge_domain_node(chain[0][0], chain[0][1])
            affected_domains.add(prev_node)

            # Algorithm 1 lines 5-14: mount each node at its parent's position in DAG
            for j in range(1, len(chain)):
                d_name, d_desc = chain[j]
                curr_node = self._add_or_merge_domain_node(d_name, d_desc)
                if not curr_node or curr_node == prev_node:
                    continue

                # Enforce DAG property (avoid cyclic dependencies)
                if not self.domain_dag.has_edge(prev_node, curr_node):
                    if not nx.has_path(self.domain_dag, curr_node, prev_node):
                        self.domain_dag.add_edge(prev_node, curr_node, relation="has subdomain")
                affected_domains.add(curr_node)
                prev_node = curr_node

            # Link object tag v_o to the terminal domain tag of its chain (E_od)
            leaf_domain = prev_node
            self.domain_to_objects.setdefault(leaf_domain, set()).add(obj_tag)
            self.object_to_domains.setdefault(obj_tag, set()).add(leaf_domain)
            if rel_desc:
                key = f"{obj_tag}||{leaf_domain}"
                self.object_domain_relations.setdefault(key, [])
                if rel_desc not in self.object_domain_relations[key]:
                    self.object_domain_relations[key].append(rel_desc)

        return affected_domains

    def organize_domain_chains(
        self,
        target_object_tags: set[str],
        llm_client: BaseLLMClient,
        show_progress: bool = True,
    ) -> set[str]:
        """Generate domain tag chains for each object tag and merge them into the DAG."""
        examples = get_domain_chain_examples(
            language=self.config.language,
            explanation_delimiter=self.config.explanation_delimiter,
            inference_delimiter=self.config.inference_delimiter,
            tuple_delimiter=self.config.tuple_delimiter,
            completion_delimiter=self.config.completion_delimiter,
        )

        chains_with_objects: list[tuple[str, list[tuple[str, str]], str]] = []
        tags_sorted = sorted(target_object_tags)
        iterator = (
            tqdm(tags_sorted, desc="Stage 1.2 Domain Tag Chains")
            if show_progress
            else tags_sorted
        )

        for obj_tag in iterator:
            prompt = PROMPT_DOMAIN_TAG_CHAIN.format(
                language=self.config.language,
                explanation_delimiter=self.config.explanation_delimiter,
                inference_delimiter=self.config.inference_delimiter,
                tuple_delimiter=self.config.tuple_delimiter,
                completion_delimiter=self.config.completion_delimiter,
                examples=examples,
                domain_tag_name=self.root_domain,
                domain_tag_description=self.config.root_domain_description,
                object_tag_name=obj_tag,
                object_tag_description=self.get_object_description(obj_tag),
            )
            raw = llm_client.generate(prompt)
            chain, rel_desc = self._parse_domain_chain_output(raw)
            chains_with_objects.append((obj_tag, chain, rel_desc))

        return self.merge_chains_into_dag(chains_with_objects)

    # ------------------------------------------------------------------
    # Stage 1.3: Domain-centric Knowledge Fusion
    # ------------------------------------------------------------------
    def _collect_neighbor_objects(
        self, domain_tag: str, subset_objects: set[str] | None = None
    ) -> set[str]:
        """Collect Nei(v_d): directly linked object tags (or descendant tags for upper nodes)."""
        direct = set(self.domain_to_objects.get(domain_tag, set()))
        if not direct:
            # For intermediate/root domain nodes with no direct leaf object tags,
            # aggregate object tags from immediate descendants for global grounding.
            for desc_node in nx.descendants(self.domain_dag, domain_tag):
                direct.update(self.domain_to_objects.get(desc_node, set()))
        if subset_objects is not None:
            direct = direct.intersection(subset_objects)
        return direct

    def _build_fusion_prompt(
        self, domain_tag: str, neighbor_objects: set[str]
    ) -> str:
        chain_nodes = self.get_chain_from_root(domain_tag)
        chain_lines = [
            f"- {n}: {self.get_domain_description(n)}" for n in chain_nodes
        ]
        domain_tag_chain_str = "\n".join(chain_lines)

        # Gather parent chain summary if available (topological order ensures parents exist)
        parent_summaries = [
            f"[{p}]: {self.domain_summaries[p]}"
            for p in chain_nodes[:-1]
            if p in self.domain_summaries
        ]
        chain_summary_str = (
            "\n".join(parent_summaries) if parent_summaries else "None (root level)."
        )

        # Cap object tags injected per prompt to avoid overflowing context window
        sorted_objs = sorted(neighbor_objects)[:40]
        obj_lines = [
            f"- {o} ({self.object_tags[o]['type']}): {self.get_object_description(o)}"
            for o in sorted_objs
            if o in self.object_tags
        ]
        object_tags_str = "\n".join(obj_lines) if obj_lines else "None."

        # Collect relationships among neighbor objects and object-domain links
        rel_lines: list[str] = []
        obj_set = set(sorted_objs)
        for edge in self.object_edges:
            if edge["source"] in obj_set and edge["target"] in obj_set:
                rel_lines.append(
                    f"- {edge['source']} -> {edge['target']}: {edge['description']}"
                )
        for o in sorted_objs:
            key = f"{o}||{domain_tag}"
            for rdesc in self.object_domain_relations.get(key, []):
                rel_lines.append(f"- {o} -> {domain_tag}: {rdesc}")
        relationships_str = "\n".join(rel_lines[:50]) if rel_lines else "None."

        return PROMPT_DOMAIN_KNOWLEDGE_FUSION.format(
            language=self.config.language,
            domain_tag_chain=domain_tag_chain_str,
            chain_summary=chain_summary_str,
            object_tags=object_tags_str,
            relationships=relationships_str,
        )

    def fuse_domain_knowledge(
        self,
        llm_client: BaseLLMClient,
        target_domains: set[str] | None = None,
        incremental_new_objects: set[str] | None = None,
        show_progress: bool = True,
    ) -> None:
        """Stage 1.3 (and 1.4 Knowledge Increment): Fuse domain summaries and vectorize K."""
        topo_nodes = list(nx.topological_sort(self.domain_dag))
        if target_domains is not None:
            nodes_to_fuse = [n for n in topo_nodes if n in target_domains]
        else:
            nodes_to_fuse = topo_nodes

        iterator = (
            tqdm(nodes_to_fuse, desc="Stage 1.3 Knowledge Fusion")
            if show_progress
            else nodes_to_fuse
        )

        updated_ids: list[str] = []
        updated_texts: list[str] = []
        updated_metas: list[dict[str, Any]] = []

        for domain_tag in iterator:
            nei_objs = self._collect_neighbor_objects(
                domain_tag, subset_objects=incremental_new_objects
            )
            prompt = self._build_fusion_prompt(domain_tag, nei_objs)
            new_summary = llm_client.generate(prompt)

            # Section 4.1.4 Knowledge increment: re-summarize old + new if updating existing node
            if incremental_new_objects is not None and domain_tag in self.domain_summaries:
                resum_prompt = PROMPT_INCREMENTAL_RESUMMARIZE.format(
                    domain_tag=domain_tag,
                    language=self.config.language,
                    old_summary=self.domain_summaries[domain_tag],
                    new_summary=new_summary,
                )
                final_summary = llm_client.generate(resum_prompt)
            else:
                final_summary = new_summary

            self.domain_summaries[domain_tag] = final_summary
            updated_ids.append(domain_tag)
            updated_texts.append(final_summary)
            updated_metas.append(
                {
                    "domain_tag": domain_tag,
                    "chain": self.get_chain_from_root(domain_tag),
                    "description": self.get_domain_description(domain_tag),
                }
            )

        if updated_ids:
            embeddings = llm_client.embed(updated_texts)
            self.vector_store.upsert(
                ids=updated_ids,
                texts=updated_texts,
                embeddings=embeddings,
                metadatas=updated_metas,
            )

    # ------------------------------------------------------------------
    # Full Build & Incremental Insertion (Section 4.1.4)
    # ------------------------------------------------------------------
    def build(
        self,
        documents: list[str],
        llm_client: BaseLLMClient,
        show_progress: bool = True,
    ) -> dict[str, Any]:
        """Run full Phase 1 construction: 1.1 -> 1.2 (DAG) -> 1.3 (Fusion & Vectorize)."""
        extracted_tags, _ = self.extract_object_tags(
            documents, llm_client, show_progress=show_progress
        )
        self.organize_domain_chains(
            extracted_tags, llm_client, show_progress=show_progress
        )
        self.fuse_domain_knowledge(llm_client, show_progress=show_progress)
        return self.get_stats()

    def incremental_insert(
        self,
        new_documents: list[str],
        llm_client: BaseLLMClient,
        show_progress: bool = True,
    ) -> dict[str, Any]:
        """Section 4.1.4: Insert new documents without rebuilding the whole graph."""
        existing_objs = set(self.object_tags.keys())

        # 1. Tag increment (object tags)
        extracted_tags, _ = self.extract_object_tags(
            new_documents, llm_client, show_progress=show_progress
        )
        brand_new_objs = extracted_tags - existing_objs
        # Also include existing object tags whose descriptions were enriched
        affected_domains: set[str] = set()
        for existing_tag in extracted_tags.intersection(existing_objs):
            affected_domains.update(self.object_to_domains.get(existing_tag, set()))

        # 2. Tag increment (domain tag chains for brand new object tags)
        if brand_new_objs:
            newly_touched = self.organize_domain_chains(
                brand_new_objs, llm_client, show_progress=show_progress
            )
            affected_domains.update(newly_touched)

        # 3. Knowledge increment (re-summarize ONLY affected domain tags)
        if affected_domains:
            self.fuse_domain_knowledge(
                llm_client,
                target_domains=affected_domains,
                incremental_new_objects=extracted_tags,
                show_progress=show_progress,
            )

        stats = self.get_stats()
        stats["incremental_new_object_tags"] = len(brand_new_objs)
        stats["incremental_affected_domains"] = len(affected_domains)
        return stats

    # ------------------------------------------------------------------
    # Diagnostics & Persistence
    # ------------------------------------------------------------------
    def get_stats(self) -> dict[str, Any]:
        is_dag = nx.is_directed_acyclic_graph(self.domain_dag)
        max_depth = nx.dag_longest_path_length(self.domain_dag) if is_dag and len(self.domain_dag) > 0 else 0
        return {
            "num_object_tags": len(self.object_tags),
            "num_object_edges": len(self.object_edges),
            "num_domain_tags": self.domain_dag.number_of_nodes(),
            "num_domain_edges": self.domain_dag.number_of_edges(),
            "num_object_domain_links": sum(len(v) for v in self.domain_to_objects.values()),
            "num_fused_summaries": len(self.domain_summaries),
            "is_valid_dag": is_dag,
            "max_dag_depth": max_depth,
        }

    def save(self, directory: str | Path) -> None:
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)

        payload = {
            "root_domain": self.root_domain,
            "object_tags": self.object_tags,
            "object_edges": self.object_edges,
            "domain_nodes": {
                n: self.domain_dag.nodes[n].get("descriptions", [])
                for n in self.domain_dag.nodes()
            },
            "domain_edges": list(self.domain_dag.edges()),
            "domain_to_objects": {k: sorted(v) for k, v in self.domain_to_objects.items()},
            "object_to_domains": {k: sorted(v) for k, v in self.object_to_domains.items()},
            "object_domain_relations": self.object_domain_relations,
            "domain_summaries": self.domain_summaries,
        }
        (out_dir / "tag_graph.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self.vector_store.save(out_dir, prefix="domain_vectors")

    @classmethod
    def load(cls, directory: str | Path, config: TagRAGConfig) -> TagKnowledgeGraph:
        in_dir = Path(directory)
        payload = json.loads((in_dir / "tag_graph.json").read_text(encoding="utf-8"))

        graph = cls(config)
        graph.root_domain = payload["root_domain"]
        graph.object_tags = payload["object_tags"]
        graph.object_edges = payload["object_edges"]

        graph.domain_dag = nx.DiGraph()
        for node, descs in payload["domain_nodes"].items():
            graph.domain_dag.add_node(node, descriptions=descs)
        for u, v in payload["domain_edges"]:
            graph.domain_dag.add_edge(u, v, relation="has subdomain")

        graph.domain_to_objects = {k: set(v) for k, v in payload["domain_to_objects"].items()}
        graph.object_to_domains = {k: set(v) for k, v in payload["object_to_domains"].items()}
        graph.object_domain_relations = payload["object_domain_relations"]
        graph.domain_summaries = payload["domain_summaries"]
        graph.vector_store = VectorStore.load(in_dir, prefix="domain_vectors")
        return graph
