"""Configuration for TagRAG (ACL 2026) using Gemini API."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass
class TagRAGConfig:
    """Hyperparameters and runtime settings for TagRAG and NaiveRAG."""

    # --- Gemini API & Model Settings ---
    gemini_api_key: str = field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY", "")
    )
    llm_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    )
    judge_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_JUDGE_MODEL", "gemini-2.5-flash")
    )

    # Embedding provider: "gemini" (recommended, no GPU needed) or "sentence_transformer"
    embedding_provider: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_PROVIDER", "gemini")
    )
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
    )

    # --- Chunking (Section 4.1.1: 1200 tokens, overlap 100) ---
    chunk_size: int = 1200
    chunk_overlap: int = 100

    # --- Domain & Language Settings ---
    language: str = "English"  # Set to "Vietnamese" for Vietnamese datasets
    root_domain_name: str = "Computer Science"
    root_domain_description: str = (
        "Computer Science is the study of computation, information, algorithms, "
        "software systems, hardware architectures, and their applications."
    )

    # --- Retrieval & Generation (Section 4.2: top-k = 3) ---
    top_k: int = 3
    naive_top_k: int = 5
    max_context_chars: int = 24000
    temperature: float = 0.0

    # --- Prompt Delimiters (Appendix C) ---
    tuple_delimiter: str = "<|>"
    record_delimiter: str = "##"
    completion_delimiter: str = "<|COMPLETE|>"
    explanation_delimiter: str = "<|EXP|>"
    inference_delimiter: str = "-->"

    # --- API Reliability / Rate Limiting ---
    max_retries: int = 5
    retry_delay: float = 2.0
    request_delay: float = 0.2

    # --- Persistence ---
    working_dir: str = "storage/tagrag"

    def ensure_working_dir(self) -> Path:
        path = Path(self.working_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path
