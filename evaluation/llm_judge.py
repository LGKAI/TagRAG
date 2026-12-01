"""Evaluation toolkit for TagRAG (Appendix C, p. 6454).

Includes:
- QuestionGenerator: Generates global QFS questions from a dataset description.
- LLMJudge: Head-to-head LLM-as-a-Judge across Comprehensiveness, Diversity,
  Empowerment, and Overall Winner with position-bias swapping (A vs B and B vs A).
"""

from __future__ import annotations

import json
import re
from typing import Any

from src.config import TagRAGConfig
from src.llm_client import BaseLLMClient, GeminiClient
from src.prompts import PROMPT_EVALUATION, PROMPT_QUESTION_GENERATION

CRITERIA = ("Comprehensiveness", "Diversity", "Empowerment", "Overall Winner")


def _extract_json_block(text: str) -> dict[str, Any]:
    """Robustly parse a JSON object from LLM output (handles markdown fences)."""
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace:
            cleaned = brace.group(0)
    return json.loads(cleaned)


class QuestionGenerator:
    """Generates global Query-Focused Summarization (QFS) questions for any corpus."""

    def __init__(
        self,
        config: TagRAGConfig | None = None,
        llm_client: BaseLLMClient | None = None,
    ) -> None:
        self.config = config or TagRAGConfig()
        self.llm_client = llm_client or GeminiClient(self.config)

    def generate_questions(self, total_description: str) -> list[str]:
        prompt = PROMPT_QUESTION_GENERATION.format(
            total_description=total_description,
            language=self.config.language,
        )
        raw = self.llm_client.generate(prompt, model=self.config.judge_model)
        questions: list[str] = []
        for line in raw.splitlines():
            match = re.match(r"^\s*[-*]?\s*Question\s*\d+\s*:\s*(.+)$", line, flags=re.I)
            if match:
                q = match.group(1).strip()
                if q:
                    questions.append(q)
        return questions


class LLMJudge:
    """Head-to-head LLM-as-a-Judge evaluator with position-bias mitigation."""

    def __init__(
        self,
        config: TagRAGConfig | None = None,
        llm_client: BaseLLMClient | None = None,
    ) -> None:
        self.config = config or TagRAGConfig()
        self.llm_client = llm_client or GeminiClient(self.config)

    def _judge_once(self, query: str, answer1: str, answer2: str) -> dict[str, Any]:
        prompt = PROMPT_EVALUATION.format(
            query=query,
            answer1=answer1,
            answer2=answer2,
        )
        raw = self.llm_client.generate(
            prompt,
            model=self.config.judge_model,
            temperature=0.0,
            response_mime_type="application/json",
        )
        return _extract_json_block(raw)

    def compare_pair(
        self,
        query: str,
        answer_a: str,
        answer_b: str,
        *,
        name_a: str = "TagRAG",
        name_b: str = "NaiveRAG",
        swap_positions: bool = True,
    ) -> dict[str, Any]:
        """Evaluate (A vs B) and optionally (B vs A) to neutralize position bias."""
        forward = self._judge_once(query, answer_a, answer_b)
        runs: list[dict[str, str]] = []

        def map_winners(result: dict[str, Any], first_name: str, second_name: str) -> dict[str, str]:
            mapped: dict[str, str] = {}
            for crit in CRITERIA:
                winner_raw = str(result.get(crit, {}).get("Winner", "")).lower()
                if "1" in winner_raw:
                    mapped[crit] = first_name
                elif "2" in winner_raw:
                    mapped[crit] = second_name
                else:
                    mapped[crit] = "Tie"
            return mapped

        runs.append(map_winners(forward, name_a, name_b))

        backward: dict[str, Any] | None = None
        if swap_positions:
            backward = self._judge_once(query, answer_b, answer_a)
            runs.append(map_winners(backward, name_b, name_a))

        # Aggregate scores across forward & backward runs (1.0 for win, 0.5 for split/tie)
        summary: dict[str, dict[str, float]] = {}
        for crit in CRITERIA:
            wins_a = sum(1 for r in runs if r[crit] == name_a)
            wins_b = sum(1 for r in runs if r[crit] == name_b)
            total = len(runs)
            summary[crit] = {
                name_a: round(wins_a / total, 4),
                name_b: round(wins_b / total, 4),
            }

        return {
            "query": query,
            "summary": summary,
            "forward_raw": forward,
            "backward_raw": backward,
        }

    def evaluate_dataset(
        self,
        records: list[dict[str, str]],
        *,
        name_a: str = "TagRAG",
        name_b: str = "NaiveRAG",
        swap_positions: bool = True,
    ) -> dict[str, Any]:
        """Evaluate a list of {'query', 'answer_a', 'answer_b'} and compute win rates (%)."""
        details = [
            self.compare_pair(
                r["query"],
                r["answer_a"],
                r["answer_b"],
                name_a=name_a,
                name_b=name_b,
                swap_positions=swap_positions,
            )
            for r in records
        ]

        n = len(details)
        win_rates: dict[str, dict[str, float]] = {}
        for crit in CRITERIA:
            if n == 0:
                win_rates[crit] = {name_a: 0.0, name_b: 0.0}
            else:
                avg_a = sum(d["summary"][crit][name_a] for d in details) / n
                avg_b = sum(d["summary"][crit][name_b] for d in details) / n
                win_rates[crit] = {
                    name_a: round(avg_a * 100, 2),
                    name_b: round(avg_b * 100, 2),
                }

        return {
            "num_questions": n,
            "win_rates_percent": win_rates,
            "details": details,
        }
