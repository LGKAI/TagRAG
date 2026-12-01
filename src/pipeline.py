"""End-to-end TagRAG Pipeline (Indexing, Incremental Insertion, Querying, Persistence)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from src.build_graph import TagKnowledgeGraph
from src.config import TagRAGConfig
from src.llm_client import BaseLLMClient, GeminiClient
from src.prompts import PROMPT_TAG_FUSED_GENERATION
from src.retriever import TagRAGRetriever


class TagRAGPipeline:
    """High-level interface for building, updating, and querying a TagRAG system."""

    def __init__(
        self,
        config: TagRAGConfig | None = None,
        llm_client: BaseLLMClient | None = None,
    ) -> None:
        self.config = config or TagRAGConfig()
        self.llm_client = llm_client or GeminiClient(self.config)
        self.graph = TagKnowledgeGraph(self.config)
        self.retriever = TagRAGRetriever(self.graph, self.config)

    def index(
        self,
        documents: list[str],
        *,
        save_after: bool = True,
        show_progress: bool = True,
    ) -> dict[str, Any]:
        """Build the Hierarchical Tag Knowledge Graph from scratch (Phase 1)."""
        t0 = time.perf_counter()
        stats = self.graph.build(
            documents, self.llm_client, show_progress=show_progress
        )
        stats["build_time_seconds"] = round(time.perf_counter() - t0, 3)
        stats["usage"] = self.llm_client.stats.to_dict()
        if save_after:
            self.save()
        return stats

    def insert(
        self,
        new_documents: list[str],
        *,
        save_after: bool = True,
        show_progress: bool = True,
    ) -> dict[str, Any]:
        """Incrementally insert new documents into the existing graph (Section 4.1.4)."""
        t0 = time.perf_counter()
        stats = self.graph.incremental_insert(
            new_documents, self.llm_client, show_progress=show_progress
        )
        stats["incremental_time_seconds"] = round(time.perf_counter() - t0, 3)
        stats["usage"] = self.llm_client.stats.to_dict()
        if save_after:
            self.save()
        return stats

    def query(
        self,
        question: str,
        *,
        top_k: int | None = None,
        response_type: str = "Multiple Paragraphs",
        use_chain: bool = True,
        use_fusion: bool = True,
    ) -> dict[str, Any]:
        """Answer a global query using Tag-guided RAG (Phase 2).

        Set `use_chain=False` for `TagRAG w/o Chain` ablation,
        or `use_fusion=False` for `TagRAG w/o Fusion` ablation.
        """
        t0 = time.perf_counter()
        retrieval = self.retriever.retrieve(
            question,
            self.llm_client,
            top_k=top_k,
            use_chain=use_chain,
            use_fusion=use_fusion,
        )

        prompt = PROMPT_TAG_FUSED_GENERATION.format(
            language=self.config.language,
            response_type=response_type,
            context_data=retrieval.context_text,
            query=question,
        )
        answer = self.llm_client.generate(prompt)
        elapsed = time.perf_counter() - t0

        return {
            "question": question,
            "answer": answer,
            "retrieval": retrieval.to_dict(),
            "ablation": {"use_chain": use_chain, "use_fusion": use_fusion},
            "latency_seconds": round(elapsed, 3),
        }

    def save(self, directory: str | Path | None = None) -> Path:
        target = Path(directory) if directory else self.config.ensure_working_dir()
        self.graph.save(target)
        return target

    @classmethod
    def load(
        cls,
        directory: str | Path,
        config: TagRAGConfig | None = None,
        llm_client: BaseLLMClient | None = None,
    ) -> TagRAGPipeline:
        cfg = config or TagRAGConfig(working_dir=str(directory))
        pipeline = cls(config=cfg, llm_client=llm_client)
        pipeline.graph = TagKnowledgeGraph.load(directory, cfg)
        pipeline.retriever = TagRAGRetriever(pipeline.graph, cfg)
        return pipeline
