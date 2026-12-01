"""Offline unit tests for TagRAG, NaiveRAG, and LLMJudge (zero Gemini API calls)."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from baselines.naive_rag import NaiveRAGPipeline
from evaluation.llm_judge import LLMJudge
from src.config import TagRAGConfig
from src.llm_client import BaseLLMClient
from src.pipeline import TagRAGPipeline


class MockLLMClient(BaseLLMClient):
    """Deterministic offline mock LLM & embedder for verifying TagRAG logic."""

    def __init__(self, config: TagRAGConfig) -> None:
        super().__init__()
        self.config = config

    def generate(
        self,
        prompt: str,
        *,
        model: str | None = None,
        temperature: float | None = None,
        response_mime_type: str | None = None,
    ) -> str:
        self.stats.llm_calls += 1
        td = self.config.tuple_delimiter
        rd = self.config.record_delimiter
        cd = self.config.completion_delimiter
        ed = self.config.explanation_delimiter
        ind = self.config.inference_delimiter

        # 1. Evaluation Judge prompt
        if '"Comprehensiveness"' in prompt:
            return json.dumps(
                {
                    "Comprehensiveness": {"Winner": "Answer 1", "Explanation": "More thorough."},
                    "Diversity": {"Winner": "Answer 1", "Explanation": "More perspectives."},
                    "Empowerment": {"Winner": "Answer 2", "Explanation": "Clear guidance."},
                    "Overall Winner": {"Winner": "Answer 1", "Explanation": "Better overall."},
                }
            )

        # 2. Object Tag Extraction prompt
        if "Summarize keywords from the text" in prompt:
            real_data = prompt.split("---Real Data---")[-1]
            if "Kafka" in real_data:
                return (
                    f'("keyword"{td}KAFKA{td}STREAMING{td}Distributed event streaming platform.){rd}\n'
                    f'("keyword"{td}APACHE SPARK{td}FRAMEWORK{td}Supports streaming with Kafka.){rd}\n'
                    f'("relationship"{td}KAFKA{td}APACHE SPARK{td}Kafka feeds streams to Spark.){cd}'
                )
            return (
                f'("keyword"{td}APACHE SPARK{td}FRAMEWORK{td}Distributed data engine.){rd}\n'
                f'("keyword"{td}RDD{td}DATA STRUCTURE{td}Resilient Distributed Dataset.){rd}\n'
                f'("relationship"{td}APACHE SPARK{td}RDD{td}Spark executes operations on RDDs.){cd}'
            )

        # 3. Domain Tag Chain prompt (intentionally tests cycle prevention on KAFKA)
        if "generate the relationship chain between them" in prompt:
            if "Object tag name: KAFKA" in prompt:
                return (
                    f"COMPUTER SCIENCE{ed}Study of computing.{ind}"
                    f"BIG DATA{ed}Large-scale data systems.{ind}"
                    f"COMPUTER SCIENCE{ed}Cycle attempt should be ignored.{ind}"
                    f"STREAM PROCESSING{ed}Real-time stream systems.{td}"
                    f"Kafka is a core system in Stream Processing.{cd}"
                )
            return (
                f"COMPUTER SCIENCE{ed}Study of computing.{ind}"
                f"DISTRIBUTED SYSTEMS{ed}Networked computing nodes.{ind}"
                f"BIG DATA{ed}Large-scale data systems.{td}"
                f"Object belongs to Big Data.{cd}"
            )

        # 4. Incremental Re-summarization prompt
        if "Combine the existing summary and the newly generated summary" in prompt:
            return "Updated merged summary combining previous and newly inserted knowledge."

        # 5. Domain-centric Knowledge Fusion prompt
        if "summarize the domain by injecting these object tags" in prompt:
            return "Fused global domain summary integrating chain context and object tags."

        # 6. Generation prompt
        return "Mock generated answer grounded in retrieved context."

    def embed(self, texts: list[str]) -> np.ndarray:
        self.stats.embed_calls += 1
        vecs = []
        for t in texts:
            digest = hashlib.sha256(t.encode("utf-8")).digest()
            arr = np.frombuffer(digest[:32], dtype=np.uint8).astype(np.float32)
            vecs.append(arr)
        return np.vstack(vecs) if vecs else np.zeros((0, 32), dtype=np.float32)


class TestTagRAGOffline(unittest.TestCase):
    def test_full_pipeline_incremental_ablation_and_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = TagRAGConfig(
                gemini_api_key="dummy",
                working_dir=str(Path(tmpdir) / "tagrag"),
                language="English",
            )
            mock_llm = MockLLMClient(cfg)
            pipe = TagRAGPipeline(config=cfg, llm_client=mock_llm)

            # Phase 1: Full build
            stats = pipe.index(
                ["Apache Spark processes massive datasets with RDD abstractions."],
                save_after=True,
                show_progress=False,
            )
            self.assertTrue(stats["is_valid_dag"])
            self.assertEqual(stats["num_object_tags"], 2)
            self.assertGreaterEqual(stats["num_domain_tags"], 3)
            self.assertEqual(stats["num_fused_summaries"], stats["num_domain_tags"])

            # Phase 1.4: Incremental insertion (including cycle attempt)
            inc_stats = pipe.insert(
                ["Kafka integrates with Apache Spark for real-time event streaming."],
                save_after=True,
                show_progress=False,
            )
            self.assertTrue(inc_stats["is_valid_dag"])
            self.assertEqual(inc_stats["incremental_new_object_tags"], 1)
            self.assertGreaterEqual(inc_stats["incremental_affected_domains"], 1)

            # Persistence round-trip
            loaded = TagRAGPipeline.load(cfg.working_dir, config=cfg, llm_client=mock_llm)
            self.assertEqual(
                loaded.graph.get_stats()["num_domain_tags"],
                pipe.graph.get_stats()["num_domain_tags"],
            )

            # Phase 2: Query (Full, w/o Chain, w/o Fusion)
            res_full = loaded.query("How does Spark process data?", use_chain=True, use_fusion=True)
            res_no_chain = loaded.query("How does Spark process data?", use_chain=False, use_fusion=True)
            res_no_fusion = loaded.query("How does Spark process data?", use_chain=True, use_fusion=False)

            self.assertTrue(res_full["answer"])
            self.assertEqual(res_no_chain["retrieval"]["chain_tags"], [])
            self.assertFalse(res_no_fusion["ablation"]["use_fusion"])

    def test_naive_rag_and_llm_judge(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = TagRAGConfig(gemini_api_key="dummy", working_dir=str(Path(tmpdir) / "naive"))
            mock_llm = MockLLMClient(cfg)
            naive = NaiveRAGPipeline(config=cfg, llm_client=mock_llm)

            idx_stats = naive.index(["Apache Spark is fast.", "Kafka handles streaming."])
            self.assertEqual(idx_stats["total_chunks"], 2)

            q_res = naive.query("What is Spark?", top_k=2)
            self.assertEqual(len(q_res["retrieved_chunk_ids"]), 2)

            judge = LLMJudge(config=cfg, llm_client=mock_llm)
            eval_res = judge.evaluate_dataset(
                [{"query": "What is Spark?", "answer_a": "TagRAG ans", "answer_b": q_res["answer"]}],
                swap_positions=True,
            )
            self.assertEqual(eval_res["num_questions"], 1)
            # Forward picks Answer 1 (TagRAG), backward picks Answer 1 (NaiveRAG) -> 50/50
            self.assertEqual(eval_res["win_rates_percent"]["Overall Winner"]["TagRAG"], 50.0)


if __name__ == "__main__":
    unittest.main()
