"""NaiveRAG Baseline (Fragment-level Vector Retrieval) for apples-to-apples comparison."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from src.build_graph import chunk_text
from src.config import TagRAGConfig
from src.llm_client import BaseLLMClient, GeminiClient, VectorStore
from src.prompts import PROMPT_NAIVE_RAG_GENERATION


class NaiveRAGPipeline:
    """Traditional chunk-based RAG sharing the same chunking, embedder, and LLM as TagRAG."""

    def __init__(
        self,
        config: TagRAGConfig | None = None,
        llm_client: BaseLLMClient | None = None,
    ) -> None:
        self.config = config or TagRAGConfig(working_dir="storage/naive_rag")
        self.llm_client = llm_client or GeminiClient(self.config)
        self.vector_store = VectorStore()
        self._chunk_counter = 0

    def index(
        self,
        documents: list[str],
        *,
        save_after: bool = True,
    ) -> dict[str, Any]:
        """Chunk documents, embed chunks, and store in vector store."""
        t0 = time.perf_counter()
        ids: list[str] = []
        texts: list[str] = []
        metas: list[dict[str, Any]] = []

        for doc_idx, doc in enumerate(documents):
            chunks = chunk_text(doc, self.config.chunk_size, self.config.chunk_overlap)
            for chunk_idx, chunk in enumerate(chunks):
                rec_id = f"chunk_{self._chunk_counter}"
                self._chunk_counter += 1
                ids.append(rec_id)
                texts.append(chunk)
                metas.append({"doc_index": doc_idx, "chunk_index": chunk_idx})

        if texts:
            embeddings = self.llm_client.embed(texts)
            self.vector_store.upsert(ids=ids, texts=texts, embeddings=embeddings, metadatas=metas)

        elapsed = time.perf_counter() - t0
        if save_after:
            self.save()

        return {
            "num_chunks_added": len(texts),
            "total_chunks": len(self.vector_store),
            "index_time_seconds": round(elapsed, 3),
            "usage": self.llm_client.stats.to_dict(),
        }

    def query(
        self,
        question: str,
        *,
        top_k: int | None = None,
        response_type: str = "Multiple Paragraphs",
    ) -> dict[str, Any]:
        """Retrieve top-k chunks by cosine similarity and generate answer."""
        t0 = time.perf_counter()
        k = top_k if top_k is not None else self.config.naive_top_k
        q_emb = self.llm_client.embed([question])[0]
        hits = self.vector_store.search(q_emb, top_k=k)

        context_parts: list[str] = []
        used = 0
        for idx, (rec, score) in enumerate(hits, start=1):
            block = f"[Excerpt {idx} | score={score:.4f}]\n{rec.text}"
            if used + len(block) > self.config.max_context_chars and context_parts:
                break
            context_parts.append(block)
            used += len(block)

        context_text = "\n\n".join(context_parts)
        prompt = PROMPT_NAIVE_RAG_GENERATION.format(
            language=self.config.language,
            response_type=response_type,
            context_data=context_text,
            query=question,
        )
        answer = self.llm_client.generate(prompt)
        elapsed = time.perf_counter() - t0

        return {
            "question": question,
            "answer": answer,
            "retrieved_chunk_ids": [rec.id for rec, _ in hits],
            "scores": [round(s, 4) for _, s in hits],
            "latency_seconds": round(elapsed, 3),
        }

    def save(self, directory: str | Path | None = None) -> Path:
        target = Path(directory) if directory else self.config.ensure_working_dir()
        self.vector_store.save(target, prefix="naive_chunks")
        return target

    @classmethod
    def load(
        cls,
        directory: str | Path,
        config: TagRAGConfig | None = None,
        llm_client: BaseLLMClient | None = None,
    ) -> NaiveRAGPipeline:
        cfg = config or TagRAGConfig(working_dir=str(directory))
        pipeline = cls(config=cfg, llm_client=llm_client)
        pipeline.vector_store = VectorStore.load(Path(directory), prefix="naive_chunks")
        pipeline._chunk_counter = len(pipeline.vector_store)
        return pipeline
