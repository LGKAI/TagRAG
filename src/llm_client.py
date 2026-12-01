"""LLM Client (Gemini API) and lightweight NumPy VectorStore (nano-vectordb style)."""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.config import TagRAGConfig


@dataclass
class UsageStats:
    """Tracks API calls, character volumes, and latency for experimental reporting."""

    llm_calls: int = 0
    embed_calls: int = 0
    total_prompt_chars: int = 0
    total_output_chars: int = 0
    total_llm_seconds: float = 0.0
    total_embed_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "llm_calls": self.llm_calls,
            "embed_calls": self.embed_calls,
            "total_prompt_chars": self.total_prompt_chars,
            "total_output_chars": self.total_output_chars,
            "total_llm_seconds": round(self.total_llm_seconds, 3),
            "total_embed_seconds": round(self.total_embed_seconds, 3),
        }


class BaseLLMClient(ABC):
    """Abstract interface for LLM generation and text embedding."""

    def __init__(self) -> None:
        self.stats = UsageStats()

    @abstractmethod
    def generate(
        self,
        prompt: str,
        *,
        model: str | None = None,
        temperature: float | None = None,
        response_mime_type: str | None = None,
    ) -> str:
        """Generate a text completion for the given prompt."""

    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """Return a 2D float32 array of shape (len(texts), dim)."""


class GeminiClient(BaseLLMClient):
    """Google Gemini API client using the official `google-genai` SDK."""

    def __init__(self, config: TagRAGConfig) -> None:
        super().__init__()
        self.config = config
        if not config.gemini_api_key:
            raise ValueError(
                "GEMINI_API_KEY is missing. Please set it in your .env file "
                "or pass it via TagRAGConfig(gemini_api_key=...)."
            )

        from google import genai  # lazy import so offline tests don't require SDK init

        self._client = genai.Client(api_key=config.gemini_api_key)
        self._local_embedder = None

        if config.embedding_provider == "sentence_transformer":
            from sentence_transformers import SentenceTransformer

            self._local_embedder = SentenceTransformer(config.embedding_model)

    def generate(
        self,
        prompt: str,
        *,
        model: str | None = None,
        temperature: float | None = None,
        response_mime_type: str | None = None,
    ) -> str:
        from google.genai import types

        target_model = model or self.config.llm_model
        temp = self.config.temperature if temperature is None else temperature

        gen_config_kwargs: dict[str, Any] = {"temperature": temp}
        if response_mime_type:
            gen_config_kwargs["response_mime_type"] = response_mime_type
        gen_config = types.GenerateContentConfig(**gen_config_kwargs)

        last_err: Exception | None = None
        for attempt in range(self.config.max_retries):
            try:
                t0 = time.perf_counter()
                response = self._client.models.generate_content(
                    model=target_model,
                    contents=prompt,
                    config=gen_config,
                )
                elapsed = time.perf_counter() - t0
                text = (response.text or "").strip()

                self.stats.llm_calls += 1
                self.stats.total_prompt_chars += len(prompt)
                self.stats.total_output_chars += len(text)
                self.stats.total_llm_seconds += elapsed

                if self.config.request_delay > 0:
                    time.sleep(self.config.request_delay)
                return text
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                wait_time = self.config.retry_delay * (2**attempt)
                time.sleep(wait_time)

        raise RuntimeError(
            f"Gemini generate failed after {self.config.max_retries} retries: {last_err}"
        ) from last_err

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        t0 = time.perf_counter()
        if self._local_embedder is not None:
            vectors = self._local_embedder.encode(
                texts, convert_to_numpy=True, normalize_embeddings=True
            )
            elapsed = time.perf_counter() - t0
            self.stats.embed_calls += 1
            self.stats.total_embed_seconds += elapsed
            return vectors.astype(np.float32)

        # Gemini Embedding API (batched for stability)
        all_vectors: list[list[float]] = []
        batch_size = 64
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            last_err: Exception | None = None
            for attempt in range(self.config.max_retries):
                try:
                    res = self._client.models.embed_content(
                        model=self.config.embedding_model,
                        contents=batch,
                    )
                    all_vectors.extend([e.values for e in res.embeddings])
                    self.stats.embed_calls += 1
                    break
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
                    time.sleep(self.config.retry_delay * (2**attempt))
            else:
                raise RuntimeError(
                    f"Gemini embed failed after {self.config.max_retries} retries: {last_err}"
                ) from last_err

        elapsed = time.perf_counter() - t0
        self.stats.total_embed_seconds += elapsed
        return np.asarray(all_vectors, dtype=np.float32)


@dataclass
class VectorRecord:
    """Single item stored in the vector retrieval library."""

    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


class VectorStore:
    """Lightweight cosine-similarity vector store inspired by nano-vectordb."""

    def __init__(self) -> None:
        self._records: dict[str, VectorRecord] = {}
        self._vectors: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self._records)

    def upsert(
        self,
        ids: list[str],
        texts: list[str],
        embeddings: np.ndarray,
        metadatas: list[dict[str, Any]] | None = None,
    ) -> None:
        if len(ids) != len(texts) or len(ids) != len(embeddings):
            raise ValueError("ids, texts, and embeddings must have equal length.")
        metas = metadatas or [{} for _ in ids]
        for rec_id, text, vec, meta in zip(ids, texts, embeddings, metas):
            vec_arr = np.asarray(vec, dtype=np.float32)
            norm = float(np.linalg.norm(vec_arr))
            if norm > 0:
                vec_arr = vec_arr / norm
            self._records[rec_id] = VectorRecord(id=rec_id, text=text, metadata=meta)
            self._vectors[rec_id] = vec_arr

    def get(self, rec_id: str) -> VectorRecord | None:
        return self._records.get(rec_id)

    def search(
        self, query_embedding: np.ndarray, top_k: int = 3
    ) -> list[tuple[VectorRecord, float]]:
        if not self._records:
            return []

        q = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        q_norm = float(np.linalg.norm(q))
        if q_norm > 0:
            q = q / q_norm

        ids = list(self._records.keys())
        mat = np.vstack([self._vectors[i] for i in ids])
        scores = mat @ q  # cosine similarity since both are L2-normalized

        k = min(top_k, len(ids))
        top_indices = np.argsort(scores)[::-1][:k]
        return [(self._records[ids[idx]], float(scores[idx])) for idx in top_indices]

    def save(self, directory: Path, prefix: str = "vectors") -> None:
        directory.mkdir(parents=True, exist_ok=True)
        ids = list(self._records.keys())
        meta_payload = [
            {
                "id": self._records[i].id,
                "text": self._records[i].text,
                "metadata": self._records[i].metadata,
            }
            for i in ids
        ]
        (directory / f"{prefix}_meta.json").write_text(
            json.dumps(meta_payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if ids:
            mat = np.vstack([self._vectors[i] for i in ids])
        else:
            mat = np.zeros((0, 0), dtype=np.float32)
        np.save(directory / f"{prefix}_matrix.npy", mat)

    @classmethod
    def load(cls, directory: Path, prefix: str = "vectors") -> VectorStore:
        store = cls()
        meta_path = directory / f"{prefix}_meta.json"
        mat_path = directory / f"{prefix}_matrix.npy"
        if not meta_path.exists():
            return store

        meta_payload = json.loads(meta_path.read_text(encoding="utf-8"))
        mat = np.load(mat_path) if mat_path.exists() else np.zeros((0, 0), dtype=np.float32)
        for idx, item in enumerate(meta_payload):
            rec_id = item["id"]
            store._records[rec_id] = VectorRecord(
                id=rec_id,
                text=item["text"],
                metadata=item.get("metadata", {}),
            )
            store._vectors[rec_id] = mat[idx].astype(np.float32)
        return store
