"""Phase 2 of TagRAG: Domain-centric Retrieval & Hierarchical Tag Chain Integration.

Implements:
- Section 4.2.1: Domain-centric Knowledge Retrieval (Ret_tag)
- Section 4.2.2: Hierarchical Tag Chain Integration (Ret_chain)
- Section 4.2.3: Context budgeting (prioritizing S'_t then S'_c)
- Ablation switches: `use_chain` (w/o Chain) and `use_fusion` (w/o Fusion)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.build_graph import TagKnowledgeGraph
from src.config import TagRAGConfig
from src.llm_client import BaseLLMClient


@dataclass
class RetrievalResult:
    """Structured output of TagRAG Phase 2 retrieval."""

    query: str
    domain_tags: list[str] = field(default_factory=list)
    domain_scores: list[float] = field(default_factory=list)
    domain_summaries: list[tuple[str, str]] = field(default_factory=list)
    chain_tags: list[str] = field(default_factory=list)
    chain_summaries: list[tuple[str, str]] = field(default_factory=list)
    chains: list[list[str]] = field(default_factory=list)
    context_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "domain_tags": self.domain_tags,
            "domain_scores": [round(s, 4) for s in self.domain_scores],
            "chain_tags": self.chain_tags,
            "chains": self.chains,
            "context_chars": len(self.context_text),
        }


class TagRAGRetriever:
    """Retrieves domain-centric summaries S'_t and hierarchical chain summaries S'_c."""

    def __init__(self, graph: TagKnowledgeGraph, config: TagRAGConfig) -> None:
        self.graph = graph
        self.config = config

    def _get_node_knowledge(self, domain_tag: str, use_fusion: bool) -> str:
        """Return fused summary (full TagRAG) or raw description (w/o Fusion ablation)."""
        if use_fusion:
            return self.graph.domain_summaries.get(
                domain_tag, self.graph.get_domain_description(domain_tag)
            )
        return self.graph.get_domain_description(domain_tag)

    def retrieve(
        self,
        query: str,
        llm_client: BaseLLMClient,
        *,
        top_k: int | None = None,
        use_chain: bool = True,
        use_fusion: bool = True,
    ) -> RetrievalResult:
        """Run Stage 2.1 (Ret_tag) and Stage 2.2 (Ret_chain) and assemble context."""
        k = top_k if top_k is not None else self.config.top_k
        q_emb = llm_client.embed([query])[0]

        # Stage 2.1: Domain-centric Knowledge Retrieval -> (V'_t, S'_t)
        hits = self.graph.vector_store.search(q_emb, top_k=k)
        v_t: list[str] = []
        scores: list[float] = []
        s_t: list[tuple[str, str]] = []

        for rec, score in hits:
            d_tag = rec.id
            v_t.append(d_tag)
            scores.append(score)
            s_t.append((d_tag, self._get_node_knowledge(d_tag, use_fusion=use_fusion)))

        # Stage 2.2: Hierarchical Tag Chain Integration -> (V'_c, S'_c)
        v_c: list[str] = []
        s_c: list[tuple[str, str]] = []
        chains: list[list[str]] = []
        seen_tags = set(v_t)

        if use_chain:
            for d_tag in v_t:
                chain = self.graph.get_chain_from_root(d_tag)
                if chain:
                    chains.append(chain)
                # Traverse ancestors from nearest parent up to root
                for ancestor in reversed(chain[:-1]):
                    if ancestor not in seen_tags:
                        seen_tags.add(ancestor)
                        v_c.append(ancestor)
                        s_c.append(
                            (
                                ancestor,
                                self._get_node_knowledge(ancestor, use_fusion=use_fusion),
                            )
                        )

        # Stage 2.3: Assemble context prioritizing S'_t first, then S'_c within budget
        context_text = self._assemble_context(s_t, s_c, chains)

        return RetrievalResult(
            query=query,
            domain_tags=v_t,
            domain_scores=scores,
            domain_summaries=s_t,
            chain_tags=v_c,
            chain_summaries=s_c,
            chains=chains,
            context_text=context_text,
        )

    def _assemble_context(
        self,
        s_t: list[tuple[str, str]],
        s_c: list[tuple[str, str]],
        chains: list[list[str]],
    ) -> str:
        budget = self.config.max_context_chars
        sections: list[str] = []
        used = 0

        if chains:
            chain_header = "### Hierarchical Domain Tag Chains\n" + "\n".join(
                f"- {' -> '.join(c)}" for c in chains
            )
            sections.append(chain_header)
            used += len(chain_header)

        # Priority 1: Direct domain tag summaries (S'_t)
        primary_lines = ["\n### Primary Domain Knowledge Summaries"]
        for tag, summary in s_t:
            entry = f"\n**[{tag}]**\n{summary}"
            if used + len(entry) > budget and len(primary_lines) > 1:
                break
            primary_lines.append(entry)
            used += len(entry)
        sections.append("\n".join(primary_lines))

        # Priority 2: Ancestor chain summaries (S'_c)
        if s_c and used < budget:
            chain_lines = ["\n### Higher-Level Chain Context Summaries"]
            for tag, summary in s_c:
                entry = f"\n**[{tag}]**\n{summary}"
                if used + len(entry) > budget:
                    break
                chain_lines.append(entry)
                used += len(entry)
            if len(chain_lines) > 1:
                sections.append("\n".join(chain_lines))

        return "\n".join(sections).strip()
