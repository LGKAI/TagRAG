#!/usr/bin/env python3
"""Stage 4 Comprehensive Evaluation Pipeline for TagRAG (Vi-HanNom-RAG).

Implements all 3 evaluation layers specified in docs/TagRAG_Research_Plan.md:
  Layer 1 (--stage auto):
    Automatic metrics on Group B (24 Grounded Multi-fact QA, 99 key_facts):
      - ROUGE-L (F1, Precision, Recall) using Unicode-normalized Vietnamese word tokenizer
      - BERTScore (multilingual, e.g. xlm-roberta-large) [optional GPU]
      - BGE-M3 Semantic Cosine Similarity [optional GPU]
      - Key-Fact Recall (lexical/entity-year recall + optional BGE-M3 semantic recall)
  Layer 2 (--stage judge):
    Pairwise LLM-as-a-Judge across all 7 comparison pairs:
      - 4 TagRAG Appendix C criteria: Comprehensiveness, Diversity, Empowerment, Overall Winner
      - Mandatory A/B position swap (forward A|B + backward B|A) at temperature=0.0
      - Per-question JSONL checkpointing & automatic resume per (judge, pair)
  Layer 3 (--stage aggregate):
    Merges Layer 1 + all Judge outputs, computes Inter-Judge Agreement (Cohen's kappa
    and raw agreement %), breaks down win rates by Group A/B and book scope
    (VPO_01, VPO_02, VPO_03, VPO_01+VPO_02, CROSS), extracts qualitative Error Analysis
    candidates, and writes outputs/evaluation/eval_summary.json + outputs/evaluation/eval_report.md.

All stages can also be run individually or sequentially via --stage all.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import hashlib
from itertools import product
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

# Ensure local imports work regardless of current working directory
_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from openai_llm_client import OpenAICompatibleClient, load_config, strip_thinking_tags  # noqa: E402

CRITERIA = ("Comprehensiveness", "Diversity", "Empowerment", "Overall Winner")

# Standard 7 comparison pairs from docs/TagRAG_Research_Plan.md (frozen Stage 4)
DEFAULT_PAIRS: list[tuple[str, str, str]] = [
    ("tagrag_full_vs_zeroshot", "tagrag_full", "zeroshot"),
    ("tagrag_full_vs_naiverag", "tagrag_full", "naiverag"),
    ("tagrag_full_vs_wo_chain", "tagrag_full", "tagrag_wo_chain"),
    ("tagrag_full_vs_wo_fusion", "tagrag_full", "tagrag_wo_fusion"),
    ("tagrag_v2_vs_v1", "tagrag_v2", "tagrag_v1"),
    ("tagrag_full_vs_v2", "tagrag_full", "tagrag_v2"),
    ("tagrag_full_vs_lightrag", "tagrag_full", "lightrag"),
]

# Optional Stage 5 extension pairs (run when selected or when tagrag_hybrid is present)
OPTIONAL_PAIRS: list[tuple[str, str, str]] = [
    ("tagrag_hybrid_vs_tagrag_full", "tagrag_hybrid", "tagrag_full"),
    ("tagrag_hybrid_vs_naiverag", "tagrag_hybrid", "naiverag"),
    ("tagrag_hybrid_vs_lightrag", "tagrag_hybrid", "lightrag"),
    ("tagrag_hybrid_v2_vs_tagrag_full", "tagrag_hybrid_v2", "tagrag_full"),
    ("tagrag_hybrid_v2_vs_naiverag", "tagrag_hybrid_v2", "naiverag"),
    ("tagrag_hybrid_v2_vs_tagrag_hybrid", "tagrag_hybrid_v2", "tagrag_hybrid"),
]

# Expected output file mapping (frozen 8 Stage 4 methods)
METHOD_FILE_MAP: dict[str, tuple[str, str | None]] = {
    "zeroshot": ("zeroshot.jsonl", None),
    "naiverag": ("naiverag.jsonl", None),
    "tagrag_full": ("tagrag_full.jsonl", None),
    "tagrag_wo_chain": ("tagrag_wo_chain.jsonl", None),
    "tagrag_wo_fusion": ("tagrag_wo_fusion.jsonl", None),
    "tagrag_v1": ("tagrag_inc_v1_v2.jsonl", "tagrag_v1"),
    "tagrag_v2": ("tagrag_inc_v1_v2.jsonl", "tagrag_v2"),
    "lightrag": ("lightrag.jsonl", None),
}

# Optional Stage 5 extension methods (auto-discovered when present)
OPTIONAL_METHOD_FILE_MAP: dict[str, tuple[str, str | None]] = {
    "tagrag_hybrid": ("tagrag_hybrid.jsonl", None),
    "tagrag_hybrid_v2": ("tagrag_hybrid_v2.jsonl", None),
    "tagrag_hybrid_v2_global_heavy": ("tagrag_hybrid_v2_global_heavy.jsonl", None),
}

# Compact Vietnamese stopword list for Key-Fact lexical overlap scoring
VI_STOPWORDS: set[str] = {
    "và", "của", "là", "các", "trong", "cho", "với", "được", "một", "những",
    "để", "có", "như", "từ", "đã", "khi", "về", "ở", "tại", "bởi", "vì",
    "nên", "mà", "thì", "nhưng", "hay", "hoặc", "rằng", "đó", "này", "này",
    "sau", "trước", "theo", "qua", "trên", "dưới", "cũng", "vẫn", "còn",
    "không", "chỉ", "hơn", "nhất", "rất", "lại", "ra", "vào", "đến", "tới",
    "người", "sự", "việc", "cách", "bài", "ông", "bà", "họ", "mình", "ta",
    "do", "nếu", "tuy", "dù", "vừa", "đều", "nhiều", "ít", "khác", "cùng",
    "nhau", "tạo", "làm", "nêu", "thể", "hiện", "gồm", "gọi", "thành",
}

# Bilingual-safe TagRAG Appendix C Evaluation Prompt (strict JSON output)
PROMPT_JUDGE_PAIRWISE = """---Role---
You are an expert evaluator in Vietnamese and Sino-Vietnamese (Hán–Việt) classical literature and philosophy.
Evaluate two Vietnamese answers to the same question based on three criteria: **Comprehensiveness**, **Diversity**, and **Empowerment**.
- **Comprehensiveness**: How much concrete detail, factual grounding, and coverage does the answer provide across all aspects of the question?
- **Diversity**: How varied and rich is the answer in providing multiple perspectives, cross-work connections, and analytical insights?
- **Empowerment**: How well does the answer help the reader understand the topic deeply, synthesize concepts, and make informed scholarly judgments?

IMPORTANT RULES:
1. Ignore formatting fluff and judge strictly by factual depth, relevance, grounded evidence (authors, works, historical context, concepts), and analytical coherence.
2. Do NOT favor an answer simply because it appears first or second.
3. For each criterion, choose strictly either "Answer 1" or "Answer 2" (never both). Then select an "Overall Winner" ("Answer 1" or "Answer 2").
4. Output ONLY a valid JSON object with no extra text before or after it.

---Question---
{query}

---Answer 1---
{answer1}

---Answer 2---
{answer2}

---Required JSON Output Format---
{{"Comprehensiveness": {{"Winner": "Answer 1 or Answer 2", "Explanation": "Brief reason (1-2 sentences)"}}, "Diversity": {{"Winner": "Answer 1 or Answer 2", "Explanation": "Brief reason (1-2 sentences)"}}, "Empowerment": {{"Winner": "Answer 1 or Answer 2", "Explanation": "Brief reason (1-2 sentences)"}}, "Overall Winner": {{"Winner": "Answer 1 or Answer 2", "Explanation": "Brief summary (1-2 sentences)"}}}}"""


# ---------------------------------------------------------------------------
# IO Helpers
# ---------------------------------------------------------------------------
def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_questions(questions_path: Path) -> list[dict[str, Any]]:
    return load_jsonl(questions_path)


def discover_method_outputs(outputs_dir: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """Load all available method answers indexed as methods[method_name][qid] = row."""
    methods: dict[str, dict[str, dict[str, Any]]] = {}
    if (outputs_dir / "inference").is_dir():
        outputs_dir = outputs_dir / "inference"
    all_method_files = {**METHOD_FILE_MAP, **OPTIONAL_METHOD_FILE_MAP}
    for method_name, (filename, filter_method) in all_method_files.items():
        fpath = outputs_dir / filename
        if not fpath.is_file():
            continue
        rows = load_jsonl(fpath)
        by_qid: dict[str, dict[str, Any]] = {}
        for row in rows:
            if filter_method is not None and row.get("method") != filter_method:
                continue
            qid = row.get("qid")
            if not qid or qid in by_qid:
                raise ValueError(f"{filename}: missing or duplicate qid {qid!r} for {method_name}")
            if row.get("method", method_name) != method_name:
                raise ValueError(f"{filename}: unexpected method for {qid}")
            by_qid[qid] = row
        if by_qid:
            methods[method_name] = by_qid
    return methods


def validate_stage4_inputs(questions, methods):
    """Verify the frozen Kaggle evaluation set before allocating GPU time."""
    ids = {q["qid"] for q in questions}
    groups = Counter(q["group"] for q in questions)
    if len(ids) != 84 or groups != {"A": 60, "B": 24} or not all(q["question"].strip() for q in questions):
        raise ValueError("Expected 84 unique questions (60 A, 24 B)")
    grounded = [q for q in questions if q["group"] == "B"]
    if sum(len(q["key_facts"]) for q in grounded) != 99 or any(
        not q["reference_answer"].strip() or not q["key_facts"] for q in grounded
    ):
        raise ValueError("Expected 24 references and 99 key facts")
    for name in METHOD_FILE_MAP:
        answers = methods.get(name, {})
        if set(answers) != ids:
            raise ValueError(f"{name}: mismatched IDs {sorted(ids ^ set(answers))}")
        for qid, row in answers.items():
            if row.get("error") or not (row.get("answer") or "").strip():
                raise ValueError(f"{name}: invalid answer for {qid}")


# ---------------------------------------------------------------------------
# Vietnamese Normalization & Layer 1 Automatic Metrics (Group B)
# ---------------------------------------------------------------------------
def clean_markdown(text: str) -> str:
    """Strip Markdown syntax while preserving Vietnamese text and numbers."""
    text = unicodedata.normalize("NFC", text or "")
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"[*_`~>|]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def strip_diacritics(text: str) -> str:
    """Remove Vietnamese diacritics for OCR-tolerant matching."""
    text = text.replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def tokenize_vi_words(text: str) -> list[str]:
    """Unicode-normalized Vietnamese word/syllable tokenizer (tokenizer: vietnamese_unicode_word_nfc)."""
    cleaned = clean_markdown(text).lower()
    return re.findall(r"[0-9a-zà-ỹ]+", cleaned, flags=re.IGNORECASE)


def split_sentences_vi(text: str) -> list[str]:
    """Split Vietnamese text into meaningful sentence/clause segments."""
    cleaned = unicodedata.normalize("NFC", text or "")
    raw_lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    segments: list[str] = []
    for line in raw_lines:
        line_clean = clean_markdown(line)
        parts = re.split(r"(?<=[.!?;])\s+", line_clean)
        for p in parts:
            p = p.strip(" -•")
            if len(p) >= 12:
                segments.append(p)
    return segments or ([clean_markdown(text)] if clean_markdown(text) else [])


def _lcs_length(a: list[str], b: list[str]) -> int:
    """Compute LCS length using O(min(len(a), len(b))) memory."""
    if not a or not b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for tok_a in a:
        curr = [0] * (len(b) + 1)
        for j, tok_b in enumerate(b, start=1):
            if tok_a == tok_b:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = curr[j - 1] if curr[j - 1] >= prev[j] else prev[j]
        prev = curr
    return prev[-1]


def compute_rouge_l(prediction: str, reference: str) -> dict[str, float]:
    """Compute ROUGE-L Precision, Recall, and F1 on Vietnamese word tokens."""
    pred_toks = tokenize_vi_words(prediction)
    ref_toks = tokenize_vi_words(reference)
    if not pred_toks or not ref_toks:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    lcs = _lcs_length(pred_toks, ref_toks)
    prec = lcs / len(pred_toks)
    rec = lcs / len(ref_toks)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"precision": prec, "recall": rec, "f1": f1}


def score_key_fact_lexical(fact: str, prediction: str) -> dict[str, Any]:
    """Score whether an atomic key_fact is covered by prediction via lexical/entity-year overlap.

    Uses both exact NFC tokens and diacritic-stripped fallback (with mild penalty)
    to handle light OCR/tone variations, plus explicit verification of numeric/year tokens.
    """
    fact_toks = [t for t in tokenize_vi_words(fact) if t not in VI_STOPWORDS and len(t) >= 2]
    pred_toks = set(tokenize_vi_words(prediction))
    pred_nodia = {strip_diacritics(t) for t in pred_toks}

    if not fact_toks:
        return {"score": 0.0, "matched": False, "year_match": True}

    fact_nums = [t for t in fact_toks if t.isdigit()]
    num_hits = sum(1 for n in fact_nums if n in pred_toks)
    num_ratio = (num_hits / len(fact_nums)) if fact_nums else 1.0

    token_credit = 0.0
    for tok in fact_toks:
        if tok in pred_toks:
            token_credit += 1.0
        elif len(tok) >= 3 and strip_diacritics(tok) in pred_nodia:
            token_credit += 0.85

    overlap = token_credit / len(fact_toks)
    # Require both solid content overlap (>=0.45) and numeric facts not contradicted/missing
    combined = 0.8 * overlap + 0.2 * num_ratio if fact_nums else overlap
    matched = (overlap >= 0.45) and (num_ratio >= 0.5)
    return {
        "score": round(combined, 4),
        "overlap": round(overlap, 4),
        "num_ratio": round(num_ratio, 4),
        "matched": matched,
    }


def run_auto_metrics(
    questions: list[dict[str, Any]],
    methods: dict[str, dict[str, dict[str, Any]]],
    *,
    bertscore_model: str | None = "xlm-roberta-large",
    bge_model: str | None = "BAAI/bge-m3",
    device: str = "cuda",
    semantic_fact_threshold: float = 0.72,
    skip_gpu_metrics: bool = False,
) -> dict[str, Any]:
    """Compute Layer 1 automatic metrics on Group B (24 questions, 99 key_facts)."""
    group_b = [q for q in questions if q.get("group") == "B"]
    total_facts = sum(len(q.get("key_facts", [])) for q in group_b)

    # Optional BGE-M3 encoder for dense semantic similarity & semantic Key-Fact Recall
    st_model = None
    if not skip_gpu_metrics and bge_model:
        try:
            import torch
            from sentence_transformers import SentenceTransformer

            actual_dev = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
            print(f"[Layer 1] Loading embedding model {bge_model} on {actual_dev}...")
            st_model = SentenceTransformer(bge_model, device=actual_dev)
        except Exception as exc:  # noqa: BLE001
            print(f"[Layer 1] Warning: could not load {bge_model} ({exc}); skipping BGE-M3 metrics.")
            st_model = None

    # Optional BERTScore
    bert_scorer_fn = None
    actual_bs_device = "cpu"
    if not skip_gpu_metrics and bertscore_model:
        try:
            import torch
            from bert_score import BERTScorer

            actual_bs_device = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
            bert_scorer_fn = BERTScorer(model_type=bertscore_model, device=actual_bs_device).score
        except Exception as exc:  # noqa: BLE001
            print(f"[Layer 1] Warning: bert_score unavailable ({exc}); skipping BERTScore.")

    # Pre-encode reference answers and key facts with BGE-M3 if available
    ref_embeddings: dict[str, Any] = {}
    fact_embeddings: dict[str, Any] = {}
    if st_model is not None:
        refs_clean = [clean_markdown(q["reference_answer"]) for q in group_b]
        ref_vecs = st_model.encode(refs_clean, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
        for q, vec in zip(group_b, ref_vecs):
            ref_embeddings[q["qid"]] = vec

        all_facts_flat: list[tuple[str, int, str]] = []
        for q in group_b:
            for idx, fact in enumerate(q.get("key_facts", [])):
                all_facts_flat.append((q["qid"], idx, clean_markdown(fact)))
        if all_facts_flat:
            f_vecs = st_model.encode(
                [x[2] for x in all_facts_flat],
                normalize_embeddings=True,
                batch_size=64,
                show_progress_bar=False,
            )
            for (qid, idx, _), vec in zip(all_facts_flat, f_vecs):
                fact_embeddings.setdefault(qid, []).append(vec)

    method_results: dict[str, Any] = {}
    for method_name, by_qid in methods.items():
        preds_clean: list[str] = []
        refs_clean: list[str] = []
        valid_qs: list[dict[str, Any]] = []

        rouge_p_list: list[float] = []
        rouge_r_list: list[float] = []
        rouge_f1_list: list[float] = []

        lex_fact_hits = 0
        lex_fact_scores: list[float] = []
        sem_fact_hits = 0
        sem_fact_max_sims: list[float] = []
        bge_ref_sims: list[float] = []
        per_question: list[dict[str, Any]] = []

        for q in group_b:
            qid = q["qid"]
            if qid not in by_qid:
                continue
            pred_raw = by_qid[qid].get("answer", "")
            ref_raw = q.get("reference_answer", "")
            pred_c = clean_markdown(pred_raw)
            ref_c = clean_markdown(ref_raw)

            valid_qs.append(q)
            preds_clean.append(pred_c)
            refs_clean.append(ref_c)

            rl = compute_rouge_l(pred_raw, ref_raw)
            rouge_p_list.append(rl["precision"])
            rouge_r_list.append(rl["recall"])
            rouge_f1_list.append(rl["f1"])

            q_facts = q.get("key_facts", [])
            q_lex_hits = 0
            for fact in q_facts:
                kf_res = score_key_fact_lexical(fact, pred_raw)
                lex_fact_scores.append(kf_res["score"])
                if kf_res["matched"]:
                    lex_fact_hits += 1
                    q_lex_hits += 1

            q_sem_hits = None
            q_bge_sim = None
            if st_model is not None:
                import numpy as np

                pred_vec = st_model.encode([pred_c], normalize_embeddings=True, show_progress_bar=False)[0]
                q_bge_sim = float(np.dot(pred_vec, ref_embeddings[qid]))
                bge_ref_sims.append(q_bge_sim)

                sents = split_sentences_vi(pred_raw)
                sent_vecs = st_model.encode(sents, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
                q_sem_hits = 0
                for f_vec in fact_embeddings.get(qid, []):
                    sims = sent_vecs @ f_vec
                    max_s = float(np.max(sims)) if len(sims) > 0 else 0.0
                    sem_fact_max_sims.append(max_s)
                    if max_s >= semantic_fact_threshold:
                        sem_fact_hits += 1
                        q_sem_hits += 1

            per_question.append(
                {
                    "qid": qid,
                    "scope": q.get("scope"),
                    "rouge_l_f1": round(rl["f1"], 4),
                    "rouge_l_recall": round(rl["recall"], 4),
                    "key_fact_lex_hits": q_lex_hits,
                    "key_fact_sem_hits": q_sem_hits,
                    "num_key_facts": len(q_facts),
                    "bge_ref_cosine": round(q_bge_sim, 4) if q_bge_sim is not None else None,
                    "pred_words": len(tokenize_vi_words(pred_raw)),
                }
            )

        # BERTScore batch for this method
        bs_p = bs_r = bs_f1 = None
        if bert_scorer_fn is not None and preds_clean:
            print(f"[Layer 1] Computing BERTScore ({bertscore_model}) for {method_name}...")
            P, R, F1 = bert_scorer_fn(
                preds_clean,
                refs_clean,
                batch_size=4,
                verbose=False,
            )
            bs_p = round(float(P.mean().item()), 4)
            bs_r = round(float(R.mean().item()), 4)
            bs_f1 = round(float(F1.mean().item()), 4)
            for idx, item in enumerate(per_question):
                item["bertscore_f1"] = round(float(F1[idx].item()), 4)

        n_q = max(1, len(valid_qs))
        n_f = max(1, total_facts)
        method_results[method_name] = {
            "num_questions": len(valid_qs),
            "num_key_facts": total_facts,
            "rouge_l": {
                "precision": round(sum(rouge_p_list) / n_q, 4),
                "recall": round(sum(rouge_r_list) / n_q, 4),
                "f1": round(sum(rouge_f1_list) / n_q, 4),
            },
            "bertscore": (
                {"precision": bs_p, "recall": bs_r, "f1": bs_f1, "model": bertscore_model}
                if bs_f1 is not None
                else None
            ),
            "bge_m3_ref_cosine": (
                round(sum(bge_ref_sims) / len(bge_ref_sims), 4) if bge_ref_sims else None
            ),
            "key_fact_lexical_recall": round(lex_fact_hits / n_f, 4),
            "key_fact_lexical_hits": lex_fact_hits,
            "key_fact_lexical_avg_score": round(sum(lex_fact_scores) / max(1, len(lex_fact_scores)), 4),
            "key_fact_semantic_recall": (
                round(sem_fact_hits / n_f, 4) if sem_fact_max_sims else None
            ),
            "key_fact_semantic_hits": sem_fact_hits if sem_fact_max_sims else None,
            "key_fact_semantic_mean_max_cos": (
                round(sum(sem_fact_max_sims) / len(sem_fact_max_sims), 4)
                if sem_fact_max_sims
                else None
            ),
            "semantic_fact_threshold": semantic_fact_threshold,
            "per_question": per_question,
        }

    # Free GPU memory if loaded
    if st_model is not None:
        del st_model
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    return {
        "group_b_count": len(group_b),
        "total_key_facts": total_facts,
        "rouge_tokenizer": "vietnamese_unicode_word_nfc (clean_markdown + lower + [0-9a-zà-ỹ]+)",
        "bertscore_model": bertscore_model if not skip_gpu_metrics else None,
        "bge_model": bge_model if not skip_gpu_metrics else None,
        "methods": method_results,
    }


# ---------------------------------------------------------------------------
# Layer 2: Pairwise LLM-as-a-Judge (Swap A/B + Resume Checkpointing)
# ---------------------------------------------------------------------------
def parse_judge_json(raw_text: str) -> dict[str, dict[str, str]]:
    """Robustly parse JSON evaluation output from Open-Weights LLMs."""
    cleaned = strip_thinking_tags(raw_text).strip()
    # Replace smart quotes if emitted
    cleaned = cleaned.replace("“", '"').replace("”", '"')

    # Try extracting fenced JSON or outermost {...}
    candidate = cleaned
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        candidate = fence.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            candidate = cleaned[start : end + 1]

    parsed: dict[str, Any] = {}
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        # Remove trailing commas before } and retry
        fixed = re.sub(r",\s*}", "}", candidate)
        try:
            parsed = json.loads(fixed)
        except json.JSONDecodeError:
            parsed = {}

    if not isinstance(parsed, dict):
        parsed = {}
    normalized: dict[str, dict[str, str]] = {}
    key_aliases = {
        "Comprehensiveness": ["Comprehensiveness", "comprehensiveness"],
        "Diversity": ["Diversity", "diversity"],
        "Empowerment": ["Empowerment", "empowerment"],
        "Overall Winner": ["Overall Winner", "Overall", "overall_winner", "overall"],
    }

    for crit in CRITERIA:
        entry = None
        for alias in key_aliases[crit]:
            if alias in parsed and isinstance(parsed[alias], dict):
                entry = parsed[alias]
                break
        if entry is not None:
            winner_raw = str(entry.get("Winner") or entry.get("winner") or "").strip()
            expl = str(entry.get("Explanation") or entry.get("explanation") or "").strip()
        else:
            # Regex fallback for malformed JSON
            pat = rf'"{re.escape(crit.split()[0])}[^"]*"\s*:\s*\{{[^}}]*?"Winner"\s*:\s*"([^"]+)"'
            m = re.search(pat, cleaned, flags=re.IGNORECASE | re.DOTALL)
            winner_raw = m.group(1).strip() if m else ""
            expl = ""

        # Standardize winner token to "Answer 1", "Answer 2", or "Tie"
        w_low = winner_raw.lower()
        if "1" in w_low and "2" not in w_low:
            w_std = "Answer 1"
        elif "2" in w_low and "1" not in w_low:
            w_std = "Answer 2"
        else:
            w_std = "Tie"

        normalized[crit] = {"Winner": w_std, "Explanation": expl}

    return normalized


def _map_winner(choice: str, first_method: str, second_method: str) -> str:
    if choice == "Answer 1":
        return first_method
    if choice == "Answer 2":
        return second_method
    return "Tie"


def _combine_swapped(
    fwd_parsed: dict[str, dict[str, str]],
    bwd_parsed: dict[str, dict[str, str]],
    method_a: str,
    method_b: str,
) -> dict[str, dict[str, Any]]:
    """Combine forward (A|B) and backward (B|A) judge decisions to eliminate position bias."""
    combined: dict[str, dict[str, Any]] = {}
    for crit in CRITERIA:
        w_fwd = _map_winner(fwd_parsed[crit]["Winner"], method_a, method_b)
        w_bwd = _map_winner(bwd_parsed[crit]["Winner"], method_b, method_a)

        if w_fwd == w_bwd and w_fwd in (method_a, method_b):
            decision = w_fwd
            score_a = 1.0 if w_fwd == method_a else 0.0
            score_b = 1.0 - score_a
            consistent = True
        else:
            decision = "Tie"
            # Both votes count equally (0.5 each if split, 0.5 each if tie)
            votes_a = (1 if w_fwd == method_a else 0) + (1 if w_bwd == method_a else 0)
            votes_b = (1 if w_fwd == method_b else 0) + (1 if w_bwd == method_b else 0)
            if votes_a + votes_b > 0:
                score_a = votes_a / 2.0
                score_b = votes_b / 2.0
            else:
                score_a = 0.5
                score_b = 0.5
            consistent = (w_fwd == w_bwd)

        combined[crit] = {
            "forward_winner": w_fwd,
            "backward_winner": w_bwd,
            "decision": decision,
            "score_a": score_a,
            "score_b": score_b,
            "consistent": consistent,
        }
    return combined


def _truncate_for_judge(text: str, max_chars: int = 3800) -> str:
    """Keep judge prompt well within 6144-8192 context window across 2 answers."""
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + " [...]"


# Every combination of four independent binary decisions is allowed.
JUDGE_CHOICES = [
    json.dumps({key: {"Winner": winner} for key, winner in zip(CRITERIA, votes)})
    for votes in product(("Answer 1", "Answer 2"), repeat=len(CRITERIA))
]


def judge_direction(client, prompt, max_tokens):
    for retry in (False, True):
        options = {}
        if retry:
            prompt = prompt.rsplit("---Required JSON Output Format---", 1)[0]
            prompt += "\nReturn only the four Winner fields in JSON, without explanations."
            options["structured_choices"] = JUDGE_CHOICES
        raw = client.complete(prompt, temperature=0.0, max_tokens=max_tokens, **options)
        result = parse_judge_json(raw)
        if all(result[c]["Winner"] in ("Answer 1", "Answer 2") for c in CRITERIA):
            return result
    raise ValueError(f"Judge did not return four valid winners. Response prefix: {raw[:250]!r}")


def checkpoint_key(question, methods, method_a, method_b, model, max_chars):
    inputs = [PROMPT_JUDGE_PAIRWISE, model, max_chars, question,
              methods[method_a][question["qid"]]["answer"], methods[method_b][question["qid"]]["answer"]]
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def run_judge_for_pairs(
    questions: list[dict[str, Any]],
    methods: dict[str, dict[str, dict[str, Any]]],
    client: OpenAICompatibleClient,
    *,
    judge_tag: str,
    outputs_dir: Path,
    selected_pairs: list[str] | None = None,
    max_answer_chars: int = 3800,
    max_tokens: int = 512,
    concurrency: int = 4,
    limit_questions: int | None = None,
) -> list[Path]:
    """Run pairwise LLM-as-a-Judge with A/B swap and per-question JSONL checkpointing."""
    target_questions = questions[:limit_questions] if limit_questions else questions
    written_files: list[Path] = []

    pairs_to_iter = (DEFAULT_PAIRS + OPTIONAL_PAIRS) if selected_pairs else DEFAULT_PAIRS
    for pair_id, method_a, method_b in pairs_to_iter:
        if selected_pairs and pair_id not in selected_pairs:
            continue
        if method_a not in methods or method_b not in methods:
            print(
                f"[Judge:{judge_tag}] Skipping pair '{pair_id}' "
                f"(missing: {[m for m in (method_a, method_b) if m not in methods]})"
            )
            continue

        out_path = outputs_dir / f"judge_{judge_tag}_{pair_id}.jsonl"
        keys = {
            q["qid"]: checkpoint_key(q, methods, method_a, method_b, client.model, max_answer_chars)
            for q in questions if q["qid"] in methods[method_a] and q["qid"] in methods[method_b]
        }
        done_qids = set()
        if out_path.is_file():
            # Keep only complete rows for the current questions, answers and judge.
            valid = {}
            for line in out_path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue  # Interrupted JSONL append
                qid = row.get("qid")
                if (qid in keys and row.get("input_hash") == keys[qid]
                        and row.get("pair_id") == pair_id and row.get("judge_tag") == judge_tag
                        and row.get("judge_model") == client.model
                        and all(row.get(side, {}).get(c, {}).get("Winner") in ("Answer 1", "Answer 2")
                                for side in ("forward", "backward") for c in CRITERIA)):
                    row["combined"] = _combine_swapped(row["forward"], row["backward"], method_a, method_b)
                    valid[qid] = row
            tmp = out_path.with_suffix(".tmp")
            tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in valid.values()), encoding="utf-8")
            tmp.replace(out_path)
            done_qids = set(valid)

        todo = [
            q for q in target_questions
            if q["qid"] not in done_qids
            and q["qid"] in methods[method_a]
            and q["qid"] in methods[method_b]
        ]

        print(
            f"[Judge:{judge_tag}] Pair '{pair_id}' ({method_a} vs {method_b}): "
            f"{len(done_qids)} done, {len(todo)} remaining."
        )
        if not todo:
            written_files.append(out_path)
            continue

        t0 = time.perf_counter()

        def eval_one(q: dict[str, Any]) -> dict[str, Any]:
            qid = q["qid"]
            ans_a = _truncate_for_judge(methods[method_a][qid].get("answer", ""), max_answer_chars)
            ans_b = _truncate_for_judge(methods[method_b][qid].get("answer", ""), max_answer_chars)

            prompt_fwd = PROMPT_JUDGE_PAIRWISE.format(
                query=q["question"], answer1=ans_a, answer2=ans_b
            )
            prompt_bwd = PROMPT_JUDGE_PAIRWISE.format(
                query=q["question"], answer1=ans_b, answer2=ans_a
            )

            fwd_parsed = judge_direction(client, prompt_fwd, max_tokens)
            bwd_parsed = judge_direction(client, prompt_bwd, max_tokens)
            combined = _combine_swapped(fwd_parsed, bwd_parsed, method_a, method_b)
            return {
                "qid": qid,
                "group": q.get("group"),
                "scope": q.get("scope"),
                "judge_tag": judge_tag,
                "input_hash": keys[qid],
                "judge_model": client.model,
                "pair_id": pair_id,
                "method_a": method_a,
                "method_b": method_b,
                "combined": combined,
                "forward": fwd_parsed,
                "backward": bwd_parsed,
            }

        completed_count = 0
        with out_path.open("a", encoding="utf-8") as fout:
            with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
                futures = {pool.submit(eval_one, q): q["qid"] for q in todo}
                for fut in as_completed(futures):
                    try:
                        rec = fut.result()
                    except Exception as exc:
                        for pending in futures:
                            pending.cancel()
                        raise RuntimeError(f"{judge_tag}/{pair_id}/{futures[fut]}: {exc}") from exc
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    completed_count += 1
                    if completed_count % 10 == 0 or completed_count == len(todo):
                        elapsed = time.perf_counter() - t0
                        print(f"  [{judge_tag}:{pair_id}] {completed_count}/{len(todo)} ({elapsed:.1f}s)", flush=True)

        written_files.append(out_path)
    return written_files


# ---------------------------------------------------------------------------
# Layer 3: Aggregation, Inter-Judge Agreement (Cohen's Kappa) & Error Analysis
# ---------------------------------------------------------------------------
def compute_cohens_kappa(labels_1: list[str], labels_2: list[str]) -> dict[str, float]:
    """Compute raw agreement (%) and Cohen's kappa between two categorical raters."""
    n = min(len(labels_1), len(labels_2))
    if n == 0:
        return {"n": 0, "raw_agreement_pct": 0.0, "cohens_kappa": 0.0}

    l1 = labels_1[:n]
    l2 = labels_2[:n]
    agree = sum(1 for a, b in zip(l1, l2) if a == b)
    po = agree / n

    c1 = Counter(l1)
    c2 = Counter(l2)
    cats = set(c1.keys()) | set(c2.keys())
    pe = sum((c1[k] / n) * (c2[k] / n) for k in cats)
    if math.isclose(1.0 - pe, 0.0):
        kappa = 1.0 if math.isclose(po, 1.0) else 0.0
    else:
        kappa = (po - pe) / (1.0 - pe)
    return {
        "n": n,
        "raw_agreement_pct": round(po * 100.0, 2),
        "cohens_kappa": round(kappa, 4),
    }


def _summarize_judge_rows(
    rows: list[dict[str, Any]], method_a: str, method_b: str
) -> dict[str, Any]:
    """Compute win rates (%) and position consistency over a slice of judge records."""
    n = len(rows)
    if n == 0:
        return {"n": 0}
    out: dict[str, Any] = {"n": n, "criteria": {}}
    for crit in CRITERIA:
        a_sum = sum(r["combined"][crit]["score_a"] for r in rows)
        b_sum = sum(r["combined"][crit]["score_b"] for r in rows)
        cons = sum(1 for r in rows if r["combined"][crit]["consistent"])
        strict_a = sum(1 for r in rows if r["combined"][crit]["decision"] == method_a)
        strict_b = sum(1 for r in rows if r["combined"][crit]["decision"] == method_b)
        ties = n - strict_a - strict_b
        out["criteria"][crit] = {
            f"{method_a}_win_pct": round((a_sum / n) * 100.0, 2),
            f"{method_b}_win_pct": round((b_sum / n) * 100.0, 2),
            "strict_a_wins": strict_a,
            "strict_b_wins": strict_b,
            "ties_or_split": ties,
            "position_consistency_pct": round((cons / n) * 100.0, 2),
        }
    return out


def aggregate_all_results(
    questions: list[dict[str, Any]],
    methods: dict[str, dict[str, dict[str, Any]]],
    outputs_dir: Path,
    auto_metrics: dict[str, Any] | None = None,
    judge_tags: list[str] | None = None,
) -> dict[str, Any]:
    """Aggregate Layer 1 + all judge_*.jsonl files into eval_summary.json & eval_report.md."""
    q_by_id = {q["qid"]: q for q in questions}

    # Discover all judge files matching judge_<judge_tag>_<pair_id>.jsonl
    judge_data: dict[str, dict[str, dict[str, dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    judge_models: dict[str, str] = {}
    pair_methods: dict[str, tuple[str, str]] = {
        pid: (ma, mb) for pid, ma, mb in DEFAULT_PAIRS
    }

    if judge_tags:
        judge_files = [
            outputs_dir / f"judge_{tag}_{pid}.jsonl"
            for tag in judge_tags for pid in pair_methods
        ]
        for tag in judge_tags:
            for pid, _, _ in OPTIONAL_PAIRS:
                opt_path = outputs_dir / f"judge_{tag}_{pid}.jsonl"
                if opt_path.is_file():
                    judge_files.append(opt_path)
    else:
        judge_files = sorted(outputs_dir.glob("judge_*.jsonl"))
    for jfile in judge_files:
        rows = load_jsonl(jfile)
        for r in rows:
            pid = r.get("pair_id")
            jtag = r.get("judge_tag")
            qid = r.get("qid")
            if pid and jtag and qid:
                judge_data[pid][jtag][qid] = r
                if r.get("judge_model"):
                    judge_models[jtag] = r["judge_model"]
                if r.get("method_a") and r.get("method_b"):
                    pair_methods[pid] = (r["method_a"], r["method_b"])

    # Compute per-pair, per-judge, and combined multi-judge stats + Cohen's kappa
    pairwise_summary: dict[str, Any] = {}
    all_kappa_pairs: dict[str, dict[str, list[str]]] = defaultdict(
        lambda: {"j1": [], "j2": []}
    )

    for pid, (method_a, method_b) in pair_methods.items():
        if pid not in judge_data:
            continue
        judges_present = sorted(judge_data[pid].keys())
        pair_entry: dict[str, Any] = {
            "method_a": method_a,
            "method_b": method_b,
            "judges": judges_present,
            "per_judge": {},
            "combined_across_judges": {},
            "inter_judge_agreement": {},
        }

        # Per-judge breakdowns
        for jtag in judges_present:
            rows = list(judge_data[pid][jtag].values())
            slices = {
                "all": rows,
                "group_A": [r for r in rows if r.get("group") == "A"],
                "group_B": [r for r in rows if r.get("group") == "B"],
                "scope_VPO_01": [r for r in rows if r.get("scope") == "VPO_01"],
                "scope_VPO_02": [r for r in rows if r.get("scope") == "VPO_02"],
                "scope_VPO_03": [r for r in rows if r.get("scope") == "VPO_03"],
                "scope_VPO_01_02": [r for r in rows if r.get("scope") in ("VPO_01", "VPO_02")],
                "scope_CROSS": [r for r in rows if r.get("scope") == "CROSS"],
            }
            pair_entry["per_judge"][jtag] = {
                sname: _summarize_judge_rows(srows, method_a, method_b)
                for sname, srows in slices.items()
                if srows
            }

        # Combined across all judges (pool judge votes equally per question)
        pooled_rows: list[dict[str, Any]] = []
        for jtag in judges_present:
            pooled_rows.extend(judge_data[pid][jtag].values())

        pooled_slices = {
            "all": pooled_rows,
            "group_A": [r for r in pooled_rows if r.get("group") == "A"],
            "group_B": [r for r in pooled_rows if r.get("group") == "B"],
            "scope_VPO_01": [r for r in pooled_rows if r.get("scope") == "VPO_01"],
            "scope_VPO_02": [r for r in pooled_rows if r.get("scope") == "VPO_02"],
            "scope_VPO_03": [r for r in pooled_rows if r.get("scope") == "VPO_03"],
            "scope_VPO_01_02": [r for r in pooled_rows if r.get("scope") in ("VPO_01", "VPO_02")],
            "scope_CROSS": [r for r in pooled_rows if r.get("scope") == "CROSS"],
        }
        pair_entry["combined_across_judges"] = {
            sname: _summarize_judge_rows(srows, method_a, method_b)
            for sname, srows in pooled_slices.items()
            if srows
        }

        # Inter-Judge Agreement (if >= 2 judges exist)
        if len(judges_present) >= 2:
            j1, j2 = judges_present[0], judges_present[1]
            common_qids = sorted(set(judge_data[pid][j1].keys()) & set(judge_data[pid][j2].keys()))
            for crit in CRITERIA:
                l1 = [judge_data[pid][j1][qid]["combined"][crit]["decision"] for qid in common_qids]
                l2 = [judge_data[pid][j2][qid]["combined"][crit]["decision"] for qid in common_qids]
                pair_entry["inter_judge_agreement"][crit] = compute_cohens_kappa(l1, l2)
                # Use the same categories across pairs with different opponents.
                roles = {method_a: "A", method_b: "B", "Tie": "Tie"}
                all_kappa_pairs[crit]["j1"].extend(roles[x] for x in l1)
                all_kappa_pairs[crit]["j2"].extend(roles[x] for x in l2)

        pairwise_summary[pid] = pair_entry

    global_agreement: dict[str, Any] = {}
    for crit in CRITERIA:
        if all_kappa_pairs[crit]["j1"]:
            global_agreement[crit] = compute_cohens_kappa(
                all_kappa_pairs[crit]["j1"], all_kappa_pairs[crit]["j2"]
            )

    # Layer 3: Qualitative Error Analysis Candidate Extractor
    error_candidates = _extract_error_analysis_candidates(
        q_by_id, methods, judge_data, auto_metrics
    )

    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "available_methods": sorted(methods.keys()),
        "judge_models": judge_models,
        "layer1_auto_metrics": auto_metrics,
        "layer2_pairwise_judge": pairwise_summary,
        "global_inter_judge_agreement": global_agreement,
        "layer3_error_analysis_candidates": error_candidates,
    }

    (outputs_dir / "eval_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report_md = render_markdown_report(summary)
    (outputs_dir / "eval_report.md").write_text(report_md, encoding="utf-8")
    return summary


def _extract_error_analysis_candidates(
    q_by_id: dict[str, dict[str, Any]],
    methods: dict[str, dict[str, dict[str, Any]]],
    judge_data: dict[str, dict[str, dict[str, dict[str, Any]]]],
    auto_metrics: dict[str, Any] | None,
) -> dict[str, Any]:
    """Identify concrete qualitative cases for Error Analysis (Section 6 & 8 of ACL paper)."""
    candidates: dict[str, Any] = {
        "tagrag_cross_wins_vs_naiverag": [],
        "naiverag_local_wins_vs_tagrag": [],
        "tagrag_ablation_chain_wins": [],
        "ocr_audit_affected_questions": [],
    }

    # 1 & 2: TagRAG vs NaiveRAG contrast cases
    pid_nr = "tagrag_full_vs_naiverag"
    if pid_nr in judge_data:
        judges = sorted(judge_data[pid_nr].keys())
        all_qids = sorted({qid for j in judges for qid in judge_data[pid_nr][j]})
        for qid in all_qids:
            q = q_by_id.get(qid, {})
            a_scores = [
                judge_data[pid_nr][j][qid]["combined"]["Overall Winner"]["score_a"]
                for j in judges
                if qid in judge_data[pid_nr][j]
            ]
            if not a_scores:
                continue
            avg_a = sum(a_scores) / len(a_scores)
            explanations = [
                judge_data[pid_nr][j][qid]["forward"]["Overall Winner"].get("Explanation", "")
                for j in judges
                if qid in judge_data[pid_nr][j]
            ]
            item = {
                "qid": qid,
                "group": q.get("group"),
                "scope": q.get("scope"),
                "question": q.get("question"),
                "tagrag_avg_score": round(avg_a, 3),
                "judge_explanations": explanations,
            }
            if avg_a == 1.0 and q.get("scope") == "CROSS":
                candidates["tagrag_cross_wins_vs_naiverag"].append(item)
            elif avg_a == 0.0 and q.get("group") == "B" and q.get("scope") != "CROSS":
                candidates["naiverag_local_wins_vs_tagrag"].append(item)

    # 3: Ablation w/o chain contrast
    pid_wc = "tagrag_full_vs_wo_chain"
    if pid_wc in judge_data:
        judges = sorted(judge_data[pid_wc].keys())
        all_qids = sorted({qid for j in judges for qid in judge_data[pid_wc][j]})
        for qid in all_qids:
            q = q_by_id.get(qid, {})
            a_scores = [
                judge_data[pid_wc][j][qid]["combined"]["Overall Winner"]["score_a"]
                for j in judges
                if qid in judge_data[pid_wc][j]
            ]
            if a_scores and (sum(a_scores) / len(a_scores)) == 1.0:
                candidates["tagrag_ablation_chain_wins"].append(
                    {
                        "qid": qid,
                        "scope": q.get("scope"),
                        "question": q.get("question"),
                    }
                )

    # 4: Questions touching audited OCR-merge entities from graph_analysis_report.md
    ocr_terms = [
        "Nguyễn Dữ", "Nguyễn Du", "Tô Đông Pha", "Trần Thái Tông",
        "Trần Nhân Tông", "Phùng Khắc Khoan", "Kinh Phật", "Thiền uyển tập anh",
    ]
    for qid, q in sorted(q_by_id.items()):
        qtext = q.get("question", "") + " " + q.get("reference_answer", "")
        hits = [term for term in ocr_terms if term.lower() in qtext.lower()]
        if hits:
            candidates["ocr_audit_affected_questions"].append(
                {
                    "qid": qid,
                    "group": q.get("group"),
                    "scope": q.get("scope"),
                    "matched_ocr_entities": hits,
                    "question": q.get("question"),
                }
            )

    # Include evidence for side-by-side review of the same answer across systems.
    for items in candidates.values():
        for item in items[:5]:
            qid = item["qid"]
            item["answers"] = {
                name: methods[name][qid]["answer"]
                for name in ("tagrag_full", "naiverag", "lightrag", "tagrag_wo_chain")
                if qid in methods.get(name, {})
            }

    # Keep candidate lists concise
    candidates["tagrag_cross_wins_vs_naiverag"] = candidates["tagrag_cross_wins_vs_naiverag"][:10]
    candidates["naiverag_local_wins_vs_tagrag"] = candidates["naiverag_local_wins_vs_tagrag"][:10]
    candidates["tagrag_ablation_chain_wins"] = candidates["tagrag_ablation_chain_wins"][:10]
    candidates["ocr_audit_affected_questions"] = candidates["ocr_audit_affected_questions"][:15]

    # Attach Group B automatic comparison highlight if available
    if auto_metrics and "methods" in auto_metrics:
        candidates["group_b_top_method_by_lexical_kfr"] = sorted(
            [
                (m, d["key_fact_lexical_recall"], d["rouge_l"]["f1"])
                for m, d in auto_metrics["methods"].items()
            ],
            key=lambda x: x[1],
            reverse=True,
        )
    return candidates


def render_markdown_report(summary: dict[str, Any]) -> str:
    """Render publication-ready Markdown tables for Stage 4 & ACL Short Paper."""
    lines: list[str] = [
        "# Báo Cáo Đánh Giá Toàn Diện TagRAG (Stage 4 — Vi-HanNom-RAG)",
        "",
        f"- **Thời điểm tổng hợp:** `{summary['generated_at']}`",
        f"- **Phương pháp có sẵn:** {', '.join(f'`{m}`' for m in summary['available_methods'])}",
        f"- **Judge models:** `{summary['judge_models']}`",
        "",
    ]

    # Layer 1 Table
    auto = summary.get("layer1_auto_metrics")
    if auto and auto.get("methods"):
        lines.extend(
            [
                "## 1. Lớp 1 — Độ đo Tự động trên Group B (24 câu Grounded Multi-fact QA, 99 Key Facts)",
                "",
                f"> Tokenizer ROUGE-L: `{auto.get('rouge_tokenizer')}`",
                "",
                "| Method | ROUGE-L F1 | ROUGE-L Recall | BERTScore F1 | BGE-M3 Cosine | Key-Fact Lexical Recall | Key-Fact Semantic Recall |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for m, d in auto["methods"].items():
            bs_val = f"{d['bertscore']['f1']:.4f}" if d.get("bertscore") else "—"
            bge_val = f"{d['bge_m3_ref_cosine']:.4f}" if d.get("bge_m3_ref_cosine") is not None else "—"
            sem_kf = (
                f"{d['key_fact_semantic_recall']*100:.2f}% ({d['key_fact_semantic_hits']}/{d['num_key_facts']})"
                if d.get("key_fact_semantic_recall") is not None
                else "—"
            )
            lex_kf = f"{d['key_fact_lexical_recall']*100:.2f}% ({d['key_fact_lexical_hits']}/{d['num_key_facts']})"
            lines.append(
                f"| `{m}` | {d['rouge_l']['f1']:.4f} | {d['rouge_l']['recall']:.4f} | "
                f"{bs_val} | {bge_val} | {lex_kf} | {sem_kf} |"
            )
        lines.append("")

    # Layer 2 Table
    pw = summary.get("layer2_pairwise_judge", {})
    if pw:
        lines.extend(
            [
                "## 2. Lớp 2 — Pairwise LLM-as-a-Judge Win Rate (%) (Đảo vị trí A/B, Tổng hợp mọi Judge)",
                "",
                "| Cặp so sánh (`A` vs `B`) | N (votes) | Comprehensiveness (A%) | Diversity (A%) | Empowerment (A%) | **Overall (A%)** | Pos. Consistency |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for pid, entry in pw.items():
            ma, mb = entry["method_a"], entry["method_b"]
            comb = entry["combined_across_judges"].get("all")
            if not comb or comb.get("n", 0) == 0:
                continue
            c = comb["criteria"]
            lines.append(
                f"| `{ma}` vs `{mb}` | {comb['n']} | "
                f"{c['Comprehensiveness'][f'{ma}_win_pct']:.2f}% | "
                f"{c['Diversity'][f'{ma}_win_pct']:.2f}% | "
                f"{c['Empowerment'][f'{ma}_win_pct']:.2f}% | "
                f"**{c['Overall Winner'][f'{ma}_win_pct']:.2f}%** | "
                f"{c['Overall Winner']['position_consistency_pct']:.1f}% |"
            )
        lines.append("")

        # Scope breakdown for Overall Winner
        lines.extend(
            [
                "### Phân rã Overall Win Rate (A%) theo Nhóm câu hỏi & Phạm vi Sách",
                "",
                "| Cặp so sánh | Group A | Group B | VPO_01 | VPO_02 | VPO_03 | VPO_01+02 | CROSS |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for pid, entry in pw.items():
            ma, mb = entry["method_a"], entry["method_b"]
            comb_all = entry["combined_across_judges"]

            def _fmt(key: str) -> str:
                sl = comb_all.get(key)
                if not sl or sl.get("n", 0) == 0:
                    return "—"
                return f"{sl['criteria']['Overall Winner'][f'{ma}_win_pct']:.1f}%"

            lines.append(
                f"| `{ma}` vs `{mb}` | {_fmt('group_A')} | {_fmt('group_B')} | "
                f"{_fmt('scope_VPO_01')} | {_fmt('scope_VPO_02')} | {_fmt('scope_VPO_03')} | "
                f"{_fmt('scope_VPO_01_02')} | {_fmt('scope_CROSS')} |"
            )
        lines.append("")

    # Global Inter-Judge Agreement
    gia = summary.get("global_inter_judge_agreement", {})
    if gia:
        lines.extend(
            [
                "### Độ đồng thuận Liên giám khảo (Inter-Judge Agreement)",
                "",
                "| Tiêu chí | Số cặp đánh giá | Raw Agreement (%) | Cohen's $\\kappa$ |",
                "|---|---:|---:|---:|",
            ]
        )
        for crit in CRITERIA:
            if crit in gia:
                lines.append(
                    f"| {crit} | {gia[crit]['n']} | {gia[crit]['raw_agreement_pct']:.2f}% | {gia[crit]['cohens_kappa']:.4f} |"
                )
        lines.append("")

    # Layer 3 Error Analysis Candidates
    ea = summary.get("layer3_error_analysis_candidates", {})
    if ea:
        lines.extend(
            [
                "## 3. Lớp 3 — Ứng viên Phân tích Định tính & Error Analysis",
                "",
                f"- **TagRAG thắng tuyệt đối NaiveRAG trên câu `CROSS`:** `{len(ea.get('tagrag_cross_wins_vs_naiverag', []))}` ứng viên.",
                f"- **NaiveRAG thắng tuyệt đối TagRAG (nghi ngờ Local-detail loss):** `{len(ea.get('naiverag_local_wins_vs_tagrag', []))}` ứng viên.",
                f"- **TagRAG Full thắng tuyệt đối w/o Chain:** `{len(ea.get('tagrag_ablation_chain_wins', []))}` ứng viên.",
                f"- **Câu hỏi liên quan thực thể kiểm toán OCR-merge:** `{len(ea.get('ocr_audit_affected_questions', []))}` câu.",
                "",
            ]
        )
        for sec_key, title in [
            ("tagrag_cross_wins_vs_naiverag", "Ví dụ TagRAG thắng NaiveRAG (CROSS)"),
            ("naiverag_local_wins_vs_tagrag", "Ví dụ NaiveRAG thắng TagRAG (Local-detail loss)"),
            ("ocr_audit_affected_questions", "Câu hỏi liên quan kiểm toán OCR-merge"),
        ]:
            items = ea.get(sec_key, [])[:5]
            if items:
                lines.append(f"### {title}")
                for it in items:
                    extra = f" | OCR: `{it['matched_ocr_entities']}`" if "matched_ocr_entities" in it else ""
                    lines.append(f"- **`{it['qid']}`** (`{it.get('scope')}`{extra}): {it.get('question')}")
                lines.append("")

    return "\n".join(lines).strip() + "\n"


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 4 Comprehensive Evaluation for TagRAG.")
    p.add_argument(
        "--stage",
        choices=["check", "auto", "judge", "aggregate", "all"],
        default="all",
        help="Which evaluation stage to run.",
    )
    p.add_argument("--config", default="config.json", help="Path to config.json.")
    p.add_argument("--questions", default="data/eval/questions.jsonl", help="Questions JSONL.")
    p.add_argument("--outputs-dir", default="outputs", help="Directory with method outputs.")
    p.add_argument("--bertscore-model", default="xlm-roberta-large", help="BERTScore model.")
    p.add_argument("--bge-model", default="BAAI/bge-m3", help="SentenceTransformer model.")
    p.add_argument("--device", default="cuda", help="Torch device for Layer 1 models.")
    p.add_argument("--semantic-fact-threshold", type=float, default=0.72)
    p.add_argument(
        "--skip-gpu-metrics",
        action="store_true",
        help="Skip BERTScore and BGE-M3 (run fast CPU ROUGE-L + lexical Key-Fact Recall only).",
    )
    # Judge options
    p.add_argument("--judge-tags", nargs=2, help="Aggregate only these two judges over all seven pairs.")
    p.add_argument("--judge-tag", default="judge1", help="Short label for this judge (e.g. qwen14b, aya8b).")
    p.add_argument("--judge-model", default="", help="Override judge model ID served by vLLM/API.")
    p.add_argument("--judge-base-urls", default="", help="Comma-separated OpenAI-compatible base URLs.")
    p.add_argument("--judge-api-key", default="EMPTY")
    p.add_argument("--judge-concurrency", type=int, default=4)
    p.add_argument("--judge-max-tokens", type=int, default=512)
    p.add_argument("--pairs", default="", help="Comma-separated pair_ids to run (empty = all available).")
    p.add_argument("--limit-questions", type=int, default=0, help="Limit #questions for quick pilot test.")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    questions_path = Path(args.questions)
    outputs_dir = Path(args.outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    questions = load_questions(questions_path)
    methods = discover_method_outputs(outputs_dir)
    if (outputs_dir / "inference").is_dir():
        outputs_dir = outputs_dir / "evaluation"
        outputs_dir.mkdir(exist_ok=True)
    print(f"Loaded {len(questions)} questions; discovered methods: {sorted(methods.keys())}")

    if args.stage == "check":
        validate_stage4_inputs(questions, methods)
        print("OK: 8 methods x 84 answers, 7 pairs, 99 key facts")
        return

    auto_cache_path = outputs_dir / "eval_auto_metrics.json"
    auto_metrics: dict[str, Any] | None = None
    if auto_cache_path.is_file():
        auto_metrics = json.loads(auto_cache_path.read_text(encoding="utf-8"))

    if args.stage in ("auto", "all"):
        auto_metrics = run_auto_metrics(
            questions,
            methods,
            bertscore_model=args.bertscore_model or None,
            bge_model=args.bge_model or None,
            device=args.device,
            semantic_fact_threshold=args.semantic_fact_threshold,
            skip_gpu_metrics=args.skip_gpu_metrics,
        )
        auto_cache_path.write_text(
            json.dumps(auto_metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Saved Layer 1 automatic metrics to {auto_cache_path}")

    if args.stage in ("judge", "all"):
        cfg = load_config(args.config) if Path(args.config).is_file() else {"llm": {}}
        llm_cfg = dict(cfg.get("llm", {}))
        if args.judge_model:
            llm_cfg["model"] = args.judge_model
        if args.judge_base_urls:
            urls = [u.strip() for u in args.judge_base_urls.split(",") if u.strip()]
            llm_cfg["base_url"] = urls[0]
            llm_cfg["base_urls"] = urls
        llm_cfg["api_key"] = args.judge_api_key
        llm_cfg["temperature"] = 0.0
        llm_cfg["enable_thinking"] = False
        llm_cfg["concurrency"] = args.judge_concurrency

        client = OpenAICompatibleClient(llm_cfg)
        selected = [p.strip() for p in args.pairs.split(",") if p.strip()] or None
        run_judge_for_pairs(
            questions,
            methods,
            client,
            judge_tag=args.judge_tag,
            outputs_dir=outputs_dir,
            selected_pairs=selected,
            limit_questions=args.limit_questions or None,
            max_tokens=args.judge_max_tokens,
            concurrency=args.judge_concurrency,
        )
        print(f"[Judge:{args.judge_tag}] Usage stats: {client.get_stats()}")

    if args.stage in ("aggregate", "all"):
        summary = aggregate_all_results(questions, methods, outputs_dir, auto_metrics, args.judge_tags)
        print(f"Saved summary -> {outputs_dir / 'eval_summary.json'}")
        print(f"Saved report  -> {outputs_dir / 'eval_report.md'}")
        print(f"Available pairwise pairs aggregated: {list(summary['layer2_pairwise_judge'].keys())}")


if __name__ == "__main__":
    main()
