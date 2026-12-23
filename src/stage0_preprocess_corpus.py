#!/usr/bin/env python3
"""Stage 0 — Preprocess the 100%-aligned CV04 Sino-Vietnamese literary dataset
(`data/van_tho_han_viet/`) into a clean Vietnamese RAG corpus for TagRAG.

Combines TWO complementary verified layers per volume without duplication:
  1. Hand-audited 4-column parallel alignment (`04_dong_hang/VPO_0X_parallel.tsv`
     + `VPO_0X_provenance.tsv`: 9,557 rows across 544 works, 12,199 scan-verified
     corrections, 0 phonetic drift, 0 leakage) rendered cleanly per work as
     Title + Phiên âm Hán–Việt + Dịch nghĩa + Dịch thơ.
  2. Non-overlapping scholarly apparatus (biographies, prefaces, literary theory,
     and editorial/philological notes) from clean embedded PDF text (VPO_02 via
     cross-platform PyMuPDF) and deduplicated prose OCR blocks (VPO_01, VPO_03).

Outputs written to `data/processed/`:
  - corpus_docs.jsonl
  - corpus_chunks.jsonl
  - corpus_stats.json
  - DATA_REPORT.md
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF (cross-platform Windows / Linux / macOS)

# ---------------------------------------------------------------------------
# Constants & Text Normalization
# ---------------------------------------------------------------------------

EST_TOKENS_PER_VIET_WORD = 1.45

RUNNING_HEADER_PATTERNS = [
    re.compile(r"^\s*\d{1,4}\s*$"),
    re.compile(r"^\s*[IVXLCDM]{1,8}\s*$"),
    re.compile(r"^\s*H[AÁÀẢÃẠ]N[\s\-–—]+V[AĂÂ]N\s+TINH[\s\-–—]+T[UÚÙỦŨỤ][YÝỲỶỸ]\s*$", re.I),
    re.compile(r"^\s*TH[OƠỌÓÒỎÕ][\s:.\-–—]*V[AĂÂ]N\s+L[YÝỲỶỸ][\s\-–—]*TR[AẦẤẨẪẬ]N.*$", re.I),
    re.compile(r"^\s*TH[OƠỌÓÒỎÕ][\s:.\-–—]*V[AĂÂ]N\s+L[YÝỲỶỸ]\s+L[YÝỲỶỸ]\s+AN.*$", re.I),
    re.compile(r"^\s*PH[AẠ]M\s+V[AĂ]N\s+[AÁ]NH\s*$", re.I),
    re.compile(r"^\s*TH[EỂÊ]?\s+LO[AẠ]I\s+T[UỪƯ]\s+VI[EỆ]T\s+NAM\s+TH[OỜ]I\s+TRUNG\s+[ĐD][AẠ]I.*$", re.I),
    re.compile(r"^\s*PH[AẦ]N\s+(M[OỘ]T|HAI|BA)\s*$", re.I),
]

CORRUPT_GLYPH_CHARS = set("^&#~|=+*$%@\\/`_□■◆●○▪▫¤§†‡°")

VIET_VOWEL_RE = re.compile(
    r"[aeiouyAEIOUY"
    r"àáảãạăằắẳẵặâầấẩẫậ"
    r"èéẻẽẹêềếểễệ"
    r"ìíỉĩị"
    r"òóỏõọôồốổỗộơờớởỡợ"
    r"ùúủũụưừứửữự"
    r"ỳýỷỹỵ"
    r"ÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬ"
    r"ÈÉẺẼẸÊỀẾỂỄỆ"
    r"ÌÍỈĨỊ"
    r"ÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢ"
    r"ÙÚỦŨỤƯỪỨỬỮỰ"
    r"ỲÝỶỸỴ]"
)

ROMAN_NUMERAL_RE = re.compile(r"^[IVXLCDM]+$")
VIET_ACRONYM_WHITELIST = {
    "HN", "TP", "NXB", "GS", "PGS", "TS", "THCS", "THPT", "XHCN",
    "CHXHCN", "VN", "TW", "TƯ", "CS", "LLM", "NLP", "RAG", "VHV",
    "ĐVSKTT", "CM", "TVLT", "TUTA",
}


@dataclass
class BookCounters:
    aligned_works: int = 0
    aligned_rows: int = 0
    raw_pages: int = 0
    kept_pages: int = 0
    clean_chars: int = 0
    clean_words: int = 0
    dropped_lines: int = 0
    deduped_ocr_lines: int = 0
    cleaned_artifacts: int = 0


def normalize_unicode(text: str) -> str:
    """Normalize to NFC, remove invisible control chars and raw inline CJK glyphs."""
    text = unicodedata.normalize("NFC", text or "")
    text = re.sub(r"[\ufffc\u200b-\u200f\ufeff\u00ad□■▪▫]", " ", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = re.sub(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]+", " ", text)
    return text


def norm_key(text: str) -> str:
    """Diacritic-stripped alphanumeric fingerprint for fast duplicate-line detection."""
    s = unicodedata.normalize("NFD", (text or "").lower())
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = s.replace("đ", "d")
    return " ".join(re.findall(r"[0-9a-z]+", s))


def is_running_header_or_pagenum(line: str) -> bool:
    s = line.strip()
    if not s:
        return True
    for pat in RUNNING_HEADER_PATTERNS:
        if pat.match(s):
            return True
    alnum_viet = re.findall(r"[A-Za-zÀ-ỹ]", s)
    if not alnum_viet:
        return True
    if len(s) <= 4 and not VIET_VOWEL_RE.search(s):
        return True
    return False


def _has_corrupt_glyph_signature(token: str) -> bool:
    if any(ch in CORRUPT_GLYPH_CHARS for ch in token):
        return True
    core = token.strip(".,;:!?\"'“”‘’()[]{}<>-–—")
    if not core:
        return False
    if re.match(r"^[\d.,\-–/:]+$", core) or re.match(r"^[A-Za-z]{1,4}v?\.\d+$", core):
        return False
    if any(c.isdigit() for c in core) and any(ord(c) > 127 for c in core):
        return True
    if "'" in core and any(ord(c) > 127 for c in core) and any(c.isupper() for c in core):
        return True
    letters = [c for c in core if c.isalpha()]
    if len(letters) >= 2:
        if any(letters[i].islower() and letters[i + 1].isupper() for i in range(len(letters) - 1)):
            return True
        upper_count = sum(1 for c in letters if c.isupper())
        lower_count = sum(1 for c in letters if c.islower())
        if upper_count >= 2 and lower_count >= 1:
            return True
    return False


def clean_pdf_glyph_artifacts(text: str, counters: BookCounters) -> str:
    out_lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if is_running_header_or_pagenum(line):
            counters.dropped_lines += 1
            continue

        def _strip_corrupt_paren(m: re.Match[str]) -> str:
            inner = m.group(1)
            toks = inner.split()
            if not toks:
                return ""
            bad = sum(1 for t in toks if _has_corrupt_glyph_signature(t))
            if bad >= max(1, len(toks) // 2):
                counters.cleaned_artifacts += 1
                return ""
            return m.group(0)

        line = re.sub(r"\(([^()]{1,120})\)", _strip_corrupt_paren, line)
        toks = line.split()
        kept: list[str] = []
        for t in toks:
            if _has_corrupt_glyph_signature(t):
                counters.cleaned_artifacts += 1
                continue
            kept.append(t)
        cleaned = " ".join(kept)
        cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
        cleaned = re.sub(r"\(\s*\)", "", cleaned)
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
        if cleaned and not is_running_header_or_pagenum(cleaned):
            out_lines.append(cleaned)
        else:
            counters.dropped_lines += 1
    return "\n".join(out_lines)


def _is_ocr_garble_token(token: str) -> bool:
    core = token.strip(".,;:!?\"'“”‘’()[]{}<>-–—")
    if not core:
        return False
    if core.upper() in VIET_ACRONYM_WHITELIST or ROMAN_NUMERAL_RE.match(core):
        return False
    if _has_corrupt_glyph_signature(token):
        return True
    if len(core) == 1 and core.isupper() and core not in {"A", "I", "O", "U", "Y", "Ô", "Ơ", "Â", "Ă", "Ê"}:
        return True
    if len(core) <= 3 and core.isupper() and not VIET_VOWEL_RE.search(core):
        return True
    return False


def clean_ocr_line(line: str, counters: BookCounters) -> str:
    tokens = line.split()
    kept: list[str] = []
    i = 0
    while i < len(tokens):
        if _is_ocr_garble_token(tokens[i]):
            j = i + 1
            while j < len(tokens) and _is_ocr_garble_token(tokens[j]):
                j += 1
            if j - i >= 2 or _has_corrupt_glyph_signature(tokens[i]):
                counters.cleaned_artifacts += (j - i)
                i = j
                continue
            core = tokens[i].strip(".,;:!?()")
            if len(core) <= 2 and core.isalpha() and not VIET_VOWEL_RE.search(core) and core not in {"T", "V"}:
                counters.cleaned_artifacts += 1
                i += 1
                continue
        kept.append(tokens[i])
        i += 1
    cleaned = " ".join(kept)
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"\(\s*\)", "", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned


def clean_prose_block(text: str) -> str:
    lines = [re.sub(r"\s{2,}", " ", l).strip() for l in text.splitlines()]
    lines = [l for l in lines if l]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Parallel Alignment Loader (04_dong_hang/VPO_0X_parallel.tsv + provenance.tsv)
# ---------------------------------------------------------------------------

def load_aligned_works(book_dir: Path, book_id: str) -> tuple[list[dict[str, Any]], dict[int, set[str]], int]:
    """Load 100%-aligned 4-column parallel TSV grouped cleanly by `work_id`.

    Returns:
      - works: list of dicts with work_id, title, page_start, page_end, text, row_count
      - page_fingerprints: page_num -> set of normalized keys (used to deduplicate raw OCR prose)
      - total_rows: total aligned rows loaded
    """
    align_dir = book_dir / "04_dong_hang"
    tsv_path = align_dir / f"{book_id}_parallel.tsv"
    prov_path = align_dir / f"{book_id}_provenance.tsv"

    raw_rows = tsv_path.read_text(encoding="utf-8").splitlines()
    with prov_path.open("r", encoding="utf-8") as f:
        prov_rows = list(csv.DictReader(f, delimiter="\t"))

    if len(raw_rows) != len(prov_rows):
        raise ValueError(f"{book_id}: TSV ({len(raw_rows)}) != provenance ({len(prov_rows)})")

    grouped: dict[int, list[tuple[list[str], dict[str, str]]]] = {}
    page_fingerprints: dict[int, set[str]] = {}

    for line, prov in zip(raw_rows, prov_rows):
        cols = line.split("\t")
        while len(cols) < 4:
            cols.append("")
        cols = [unicodedata.normalize("NFC", c.strip()) for c in cols[:4]]
        wid = int(prov["work_id"])
        grouped.setdefault(wid, []).append((cols, prov))

        for pcol in ("page_han", "page_viet"):
            pstr = prov.get(pcol, "").strip()
            if pstr.isdigit():
                pnum = int(pstr)
                fp = page_fingerprints.setdefault(pnum, set())
                for c in cols[1:]:
                    nk = norm_key(c)
                    if len(nk) >= 12:
                        fp.add(nk)

    works: list[dict[str, Any]] = []
    for wid in sorted(grouped):
        entries = grouped[wid]
        title_am = ""
        title_nghia = ""
        am_lines: list[str] = []
        nghia_lines: list[str] = []
        tho_lines: list[str] = []
        viet_pages: list[int] = []
        han_pages: list[int] = []

        for cols, prov in entries:
            _, c_am, c_nghia, c_tho = cols
            if prov.get("page_viet", "").strip().isdigit():
                viet_pages.append(int(prov["page_viet"]))
            if prov.get("page_han", "").strip().isdigit():
                han_pages.append(int(prov["page_han"]))
            if prov.get("is_title") == "1":
                if c_am and not title_am:
                    title_am = c_am
                if c_nghia and not title_nghia:
                    title_nghia = c_nghia
                continue
            if c_am:
                am_lines.append(c_am)
            if c_nghia:
                nghia_lines.append(c_nghia)
            if c_tho:
                tho_lines.append(c_tho)

        if title_am and title_nghia and norm_key(title_am) != norm_key(title_nghia):
            title = f"{title_nghia} ({title_am})"
        else:
            title = title_nghia or title_am or f"Tác phẩm {wid}"

        # Use median-anchored page_viet span to reject stray cross-reference pages
        base_pages = sorted(viet_pages) if viet_pages else sorted(han_pages)
        if base_pages:
            med = base_pages[len(base_pages) // 2]
            inliers = [p for p in base_pages if abs(p - med) <= 35] or base_pages
            p_start = min(inliers)
            p_end = max(inliers)
        else:
            p_start, p_end = 0, 0

        blocks = [f"### Tác phẩm: {title} (Trang PDF {p_start}–{p_end})"]
        if am_lines:
            blocks.append("[Phiên âm Hán–Việt]\n" + "\n".join(am_lines))
        if nghia_lines:
            blocks.append("[Dịch nghĩa]\n" + "\n".join(nghia_lines))
        if tho_lines:
            blocks.append("[Dịch thơ]\n" + "\n".join(tho_lines))

        works.append({
            "work_id": wid,
            "title": title[:110],
            "page_start": p_start,
            "page_end": p_end,
            "row_count": len(entries),
            "text": "\n\n".join(blocks),
        })

    works.sort(key=lambda w: (w["page_start"], w["work_id"]))
    return works, page_fingerprints, len(raw_rows)


def _is_duplicate_of_aligned(line: str, page_num: int, page_fps: dict[int, set[str]]) -> bool:
    """Return True if an OCR line substantially overlaps an aligned TSV line on nearby pages."""
    nk = norm_key(line)
    if len(nk) < 14:
        return False
    for p in (page_num - 1, page_num, page_num + 1):
        fps = page_fps.get(p)
        if not fps:
            continue
        if nk in fps:
            return True
        for ref in fps:
            if len(ref) >= 16 and (nk in ref or ref in nk):
                return True
    return False


# ---------------------------------------------------------------------------
# Book 1: VPO_01 (Hán Văn Tinh Túy — Lãng Nhân)
# ---------------------------------------------------------------------------

def build_vpo_01(data_dir: Path) -> tuple[list[dict[str, Any]], BookCounters]:
    book_dir = data_dir / "CV04_VPO_01"
    works, page_fps, total_rows = load_aligned_works(book_dir, "VPO_01")
    counters = BookCounters(aligned_works=len(works), aligned_rows=total_rows)

    # Extract scholarly prose pages ONLY (Tiểu dẫn, Tiểu sử, bình luận) from OCR
    ocr_path = book_dir / "02_ocr_tho" / "ocr_results.jsonl"
    ocr_rows = [json.loads(l) for l in ocr_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    ocr_rows.sort(key=lambda r: r.get("page_num", 0))
    counters.raw_pages = len(ocr_rows)

    PROSE_MODES = {"odd_title_page", "even_page_non_han_skipped", "odd_page_bio_prose_skipped"}
    prose_by_page: dict[int, str] = {}
    for rec in ocr_rows:
        pg = rec.get("page_num", 0)
        mode = rec.get("layout_summary", {}).get("layout_mode", "")
        if mode not in PROSE_MODES:
            continue
        items = sorted(
            [it for it in rec.get("viet_items", []) if isinstance(it, dict)],
            key=lambda it: (it.get("box_xyxy", [0, 0, 0, 0])[1], it.get("box_xyxy", [0, 0, 0, 0])[0]),
        )
        lines_out: list[str] = []
        for it in items:
            y_top = it.get("box_xyxy", [0, 999, 0, 999])[1]
            conf = it.get("confidence", 1.0)
            txt = normalize_unicode(it.get("text", "")).strip()
            if not txt:
                continue
            if y_top < 85 and (is_running_header_or_pagenum(txt) or (txt.isupper() and len(txt.split()) <= 7)):
                counters.dropped_lines += 1
                continue
            if conf < 0.45 and len(re.findall(r"[A-Za-zÀ-ỹ]", txt)) < 4:
                counters.dropped_lines += 1
                continue
            if is_running_header_or_pagenum(txt):
                counters.dropped_lines += 1
                continue
            if _is_duplicate_of_aligned(txt, pg, page_fps):
                counters.deduped_ocr_lines += 1
                continue
            cleaned = clean_ocr_line(txt, counters)
            if cleaned:
                lines_out.append(cleaned)
        block = clean_prose_block("\n".join(lines_out))
        if block:
            prose_by_page[pg] = block
            counters.kept_pages += 1

    # Pair each aligned work with its surrounding prose pages (Tiểu dẫn / Tiểu sử)
    docs: list[dict[str, Any]] = []
    for idx, w in enumerate(works):
        p_start = w["page_start"]
        next_start = works[idx + 1]["page_start"] if idx + 1 < len(works) else 9999
        # Assign prose pages belonging to [p_start - 1 (if first) .. next_start - 1]
        lo = 0 if idx == 0 else p_start
        hi = next_start - 1
        attached_prose = [prose_by_page[p] for p in sorted(prose_by_page) if lo <= p <= hi]

        parts: list[str] = []
        if attached_prose:
            parts.append("[Tiểu dẫn & Khảo chứng]\n" + "\n\n".join(attached_prose))
        parts.append(w["text"])
        full_text = "\n\n".join(parts)

        counters.clean_chars += len(full_text)
        counters.clean_words += len(full_text.split())
        p_end_eff = max([w["page_end"]] + [p for p in prose_by_page if lo <= p <= hi])
        docs.append({
            "doc_id": f"VPO_01_doc_{idx + 1:03d}",
            "book_id": "VPO_01",
            "book_title": "Hán Văn Tinh Túy (Lãng Nhân)",
            "section": w["title"],
            "page_start": p_start,
            "page_end": p_end_eff,
            "text": full_text,
        })

    return docs, counters


# ---------------------------------------------------------------------------
# Book 2: VPO_02 (Thể Loại Từ Việt Nam Thời Trung Đại — Phạm Văn Ánh)
# ---------------------------------------------------------------------------

def build_vpo_02(data_dir: Path) -> tuple[list[dict[str, Any]], BookCounters]:
    book_dir = data_dir / "CV04_VPO_02"
    works, page_fps, total_rows = load_aligned_works(book_dir, "VPO_02")
    counters = BookCounters(aligned_works=len(works), aligned_rows=total_rows)

    # Locate VPO_02 PDF dynamically inside data_dir/raw_data/
    pdf_cands = list((data_dir / "raw_data").glob("*Thể loại từ*.pdf"))
    if not pdf_cands:
        pdf_cands = list(data_dir.rglob("*Thể loại từ*.pdf"))
    if not pdf_cands:
        raise FileNotFoundError(f"Could not find VPO_02 PDF under {data_dir}")
    pdf_doc = fitz.open(str(pdf_cands[0]))
    counters.raw_pages = 544 - 6 + 1  # pages 6..544

    # Part A (PDF pages 6..135): Clean embedded text (Lời nói đầu, Phần 1 lý luận, Phần 2 khảo biện)
    def _part_name(pg: int) -> str:
        if pg <= 7:
            return "Lời nói đầu"
        if pg <= 77:
            return "Phần một: Khái niệm, đặc điểm và thể loại từ tại Đông Á"
        if pg <= 135:
            return "Phần hai: Khảo biện tác giả, tác phẩm từ Việt Nam thời trung đại"
        if pg <= 526:
            return "Phần ba: Tuyển tập từ Việt Nam thời trung đại"
        return "Phụ lục 1: Các tác phẩm có tính chất từ luận của Miên Trinh"

    author_hdr_re = re.compile(r"^[A-ZÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚĂĐĨŨƠƯẠ-Ỹ\s]{5,}\s*\(\d{3,4}.*\)$")
    subsec_re = re.compile(r"^(Chương\s+[IVX\d]+|\d+\.\d+\.?\s+[A-ZÀ-Ỹ])", re.I)

    intro_pages: list[dict[str, Any]] = []
    commentary_by_page: dict[int, str] = {}

    for pg in range(6, 545):
        raw_txt = pdf_doc[pg - 1].get_text("text")
        norm = normalize_unicode(raw_txt)
        cleaned = clean_pdf_glyph_artifacts(norm, counters)
        if pg <= 135:
            cleaned = clean_prose_block(cleaned)
            if cleaned:
                counters.kept_pages += 1
                intro_pages.append({"page_num": pg, "text": cleaned})
        else:
            # Keep non-duplicate scholarly commentary/biographies from PDF pages 136..544
            kept_lines = []
            for ln in cleaned.splitlines():
                if _is_duplicate_of_aligned(ln, pg, page_fps):
                    counters.deduped_ocr_lines += 1
                    continue
                kept_lines.append(ln)
            block = clean_prose_block("\n".join(kept_lines))
            if block:
                counters.kept_pages += 1
                commentary_by_page[pg] = block

    pdf_doc.close()

    docs: list[dict[str, Any]] = []

    # Flush Part A (pages 6..135) into logical section documents
    cur_pages: list[dict[str, Any]] = []
    cur_part = ""
    cur_sub = ""

    def _flush_intro() -> None:
        if not cur_pages:
            return
        full_text = "\n\n".join(p["text"] for p in cur_pages)
        label = f"{cur_part} — {cur_sub}" if cur_sub and cur_sub != cur_part else cur_part
        counters.clean_chars += len(full_text)
        counters.clean_words += len(full_text.split())
        docs.append({
            "doc_id": f"VPO_02_doc_{len(docs) + 1:03d}",
            "book_id": "VPO_02",
            "book_title": "Thể Loại Từ Việt Nam Thời Trung Đại (Phạm Văn Ánh)",
            "section": label[:120],
            "page_start": cur_pages[0]["page_num"],
            "page_end": cur_pages[-1]["page_num"],
            "text": full_text,
        })

    for p in intro_pages:
        pg = p["page_num"]
        part = _part_name(pg)
        new_sub = next((ln.strip() for ln in p["text"].splitlines()[:4] if author_hdr_re.match(ln) or subsec_re.match(ln)), None)
        cur_words = sum(len(x["text"].split()) for x in cur_pages)
        if cur_pages and (part != cur_part or (new_sub and cur_words >= 1200) or cur_words >= 4200):
            _flush_intro()
            cur_pages = []
            cur_sub = new_sub or ""
        elif not cur_pages or (new_sub and not cur_sub):
            cur_sub = new_sub or ""
        cur_part = part
        cur_pages.append(p)
    _flush_intro()

    # Part B (pages 136..544): Group aligned works + their deduplicated PDF commentary (~3,000-4,000 words/doc)
    cur_blocks: list[str] = []
    cur_p_start = 0
    cur_p_end = 0
    cur_sec_title = ""
    used_comm_pages: set[int] = set()

    def _flush_anthology() -> None:
        if not cur_blocks:
            return
        full_text = "\n\n".join(cur_blocks)
        part = _part_name(cur_p_start)
        label = f"{part} — {cur_sec_title}" if cur_sec_title else part
        counters.clean_chars += len(full_text)
        counters.clean_words += len(full_text.split())
        docs.append({
            "doc_id": f"VPO_02_doc_{len(docs) + 1:03d}",
            "book_id": "VPO_02",
            "book_title": "Thể Loại Từ Việt Nam Thời Trung Đại (Phạm Văn Ánh)",
            "section": label[:120],
            "page_start": cur_p_start,
            "page_end": cur_p_end,
            "text": full_text,
        })

    for idx, w in enumerate(works):
        w_start = w["page_start"]
        w_end = w["page_end"]
        next_start = works[idx + 1]["page_start"] if idx + 1 < len(works) else 545
        lo = 136 if idx == 0 else w_start
        hi = min(544, max(w_end, next_start - 1))

        comm_texts = []
        for p in sorted(commentary_by_page):
            if lo <= p <= hi and p not in used_comm_pages:
                comm_texts.append(commentary_by_page[p])
                used_comm_pages.add(p)

        entry_parts = []
        if comm_texts:
            entry_parts.append("[Tiểu sử & Chú giải]\n" + "\n\n".join(comm_texts))
        entry_parts.append(w["text"])
        entry_txt = "\n\n".join(entry_parts)

        cur_words = sum(len(b.split()) for b in cur_blocks)
        part_changed = cur_blocks and (_part_name(w_start) != _part_name(cur_p_start))
        if cur_blocks and (part_changed or cur_words + len(entry_txt.split()) >= 3600):
            _flush_anthology()
            cur_blocks = []
            cur_p_start = 0
            cur_p_end = 0
            cur_sec_title = ""

        if not cur_blocks:
            cur_p_start = w_start
            cur_sec_title = w["title"]
        cur_p_end = max(cur_p_end, w_end, hi if comm_texts else w_end)
        cur_blocks.append(entry_txt)

    _flush_anthology()
    return docs, counters


# ---------------------------------------------------------------------------
# Book 3: VPO_03 (Thơ Văn Lý–Trần Tập II, Quyển Thượng — Nguyễn Huệ Chi)
# ---------------------------------------------------------------------------

def build_vpo_03(data_dir: Path) -> tuple[list[dict[str, Any]], BookCounters]:
    book_dir = data_dir / "CV04_VPO_03"
    works, page_fps, total_rows = load_aligned_works(book_dir, "VPO_03")
    counters = BookCounters(aligned_works=len(works), aligned_rows=total_rows)

    ocr_path = book_dir / "02_ocr_tho" / "ocr_results.jsonl"
    ocr_rows = [json.loads(l) for l in ocr_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    ocr_rows.sort(key=lambda r: r.get("page_num", 0))
    counters.raw_pages = len(ocr_rows) + 1

    # Extract deduplicated scholarly prose (author bios, Khảo đính, Chú thích) from OCR
    prose_by_page: dict[int, str] = {}
    for rec in ocr_rows:
        pg = rec.get("page_num", 0)
        items = sorted(
            [it for it in rec.get("viet_items", []) if isinstance(it, dict)],
            key=lambda it: (it.get("box_xyxy", [0, 0, 0, 0])[1], it.get("box_xyxy", [0, 0, 0, 0])[0]),
        )
        lines_out: list[str] = []
        for it in items:
            y_top = it.get("box_xyxy", [0, 999, 0, 999])[1]
            conf = it.get("confidence", 1.0)
            txt = normalize_unicode(it.get("text", "")).strip()
            if not txt:
                continue
            if y_top < 65 and (is_running_header_or_pagenum(txt) or len(txt) <= 25):
                counters.dropped_lines += 1
                continue
            if conf < 0.42 and len(re.findall(r"[A-Za-zÀ-ỹ]", txt)) < 4:
                counters.dropped_lines += 1
                continue
            if is_running_header_or_pagenum(txt):
                counters.dropped_lines += 1
                continue
            if _is_duplicate_of_aligned(txt, pg, page_fps):
                counters.deduped_ocr_lines += 1
                continue
            cleaned = clean_ocr_line(txt, counters)
            if cleaned:
                lines_out.append(cleaned)
        block = clean_prose_block("\n".join(lines_out))
        if block:
            prose_by_page[pg] = block
            counters.kept_pages += 1

    # Supplementary clean translation for blank PDF page 25 (Thiền Tông Chỉ Nam Tự)
    supp_cands = [
        book_dir / "01_nguon" / "bai_03_thien_tong_chi_nam_tu_dich_nghia.txt",
        *list((data_dir / "raw_data").glob("*Nam*.txt")),
    ]
    for sp in supp_cands:
        if sp.is_file():
            supp_clean = clean_prose_block(normalize_unicode(sp.read_text(encoding="utf-8")))
            if supp_clean:
                prose_by_page[25] = "THIỀN TÔNG CHỈ NAM TỰ (Bổ sung phần dịch nghĩa)\n" + supp_clean
                counters.kept_pages += 1
            break

    # Group aligned works + deduplicated biographies/editorial notes chronologically (~3,800 words/doc)
    docs: list[dict[str, Any]] = []
    cur_blocks: list[str] = []
    cur_p_start = 0
    cur_p_end = 0
    cur_sec = "TRẦN CẢNH (THÁI TÔNG, 1218–1277)"
    used_prose_pages: set[int] = set()

    author_start_re = re.compile(r"^[A-ZÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚĂĐĨŨƠƯẠ-Ỹ\s]{4,38}$")
    year_span_re = re.compile(r"\(?\d{3,4}\s*[\-–?]\s*\d{3,4}\)?")

    def _detect_author_header(text: str) -> str | None:
        lines = text.splitlines()[:6]
        for i, ln in enumerate(lines):
            if author_start_re.match(ln.strip()) and i + 1 < len(lines) and year_span_re.search(lines[i + 1]):
                return f"{ln.strip()} {lines[i + 1].strip()}"[:110]
        return None

    def _flush_vpo3() -> None:
        if not cur_blocks:
            return
        full_text = "\n\n".join(cur_blocks)
        counters.clean_chars += len(full_text)
        counters.clean_words += len(full_text.split())
        docs.append({
            "doc_id": f"VPO_03_doc_{len(docs) + 1:03d}",
            "book_id": "VPO_03",
            "book_title": "Thơ Văn Lý – Trần Tập II, Quyển Thượng (Nguyễn Huệ Chi chủ biên)",
            "section": cur_sec[:120],
            "page_start": cur_p_start,
            "page_end": cur_p_end,
            "text": full_text,
        })

    for idx, w in enumerate(works):
        w_start = w["page_start"]
        w_end = w["page_end"]
        next_start = works[idx + 1]["page_start"] if idx + 1 < len(works) else 9999
        lo = 0 if idx == 0 else w_start
        hi = max(w_end, next_start - 1)

        p_texts = []
        detected_author = None
        for p in sorted(prose_by_page):
            if lo <= p <= hi and p not in used_prose_pages:
                txt_p = prose_by_page[p]
                p_texts.append(txt_p)
                used_prose_pages.add(p)
                if detected_author is None:
                    detected_author = _detect_author_header(txt_p)

        entry_parts = []
        if p_texts:
            entry_parts.append("[Tiểu sử, Khảo đính & Chú thích]\n" + "\n\n".join(p_texts))
        entry_parts.append(w["text"])
        entry_txt = "\n\n".join(entry_parts)

        cur_words = sum(len(b.split()) for b in cur_blocks)
        if cur_blocks and ((detected_author and cur_words >= 1200) or cur_words + len(entry_txt.split()) >= 4200):
            _flush_vpo3()
            cur_blocks = []
            cur_p_start = 0
            cur_p_end = 0
            cur_sec = detected_author or w["title"]
        elif detected_author and not cur_blocks:
            cur_sec = detected_author

        if not cur_blocks:
            cur_p_start = w_start
        cur_p_end = max(cur_p_end, w_end)
        cur_blocks.append(entry_txt)

    _flush_vpo3()
    return docs, counters


# ---------------------------------------------------------------------------
# Chunking & Stats/Report Generation
# ---------------------------------------------------------------------------

def chunk_documents(
    docs: list[dict[str, Any]],
    *,
    chunk_words: int = 820,
    overlap_words: int = 70,
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for doc in docs:
        paragraphs = [p.strip() for p in doc["text"].split("\n\n") if p.strip()]
        buf: list[str] = []
        buf_words = 0
        c_idx = 0

        def _emit(text_str: str) -> None:
            nonlocal c_idx
            c_idx += 1
            wc = len(text_str.split())
            chunks.append({
                "chunk_id": f"{doc['doc_id']}_chunk_{c_idx:03d}",
                "doc_id": doc["doc_id"],
                "book_id": doc["book_id"],
                "book_title": doc["book_title"],
                "section": doc["section"],
                "page_start": doc["page_start"],
                "page_end": doc["page_end"],
                "word_count": wc,
                "est_tokens": int(round(wc * EST_TOKENS_PER_VIET_WORD)),
                "text": text_str,
            })

        for para in paragraphs:
            pw = len(para.split())
            if pw > chunk_words:
                # Split extra-long paragraph cleanly by lines while keeping any short heading in buf
                sub_lines = para.splitlines()
                for sl in sub_lines:
                    slw = len(sl.split())
                    if buf and buf_words >= 120 and buf_words + slw > chunk_words:
                        full = "\n\n".join(buf)
                        _emit(full)
                        tail_words = full.split()[-overlap_words:] if overlap_words > 0 else []
                        buf = [" ".join(tail_words)] if tail_words else []
                        buf_words = len(tail_words)
                    buf.append(sl)
                    buf_words += slw
                continue

            if buf and buf_words >= 120 and buf_words + pw > chunk_words:
                full = "\n\n".join(buf)
                _emit(full)
                tail_words = full.split()[-overlap_words:] if overlap_words > 0 else []
                buf = [" ".join(tail_words)] if tail_words else []
                buf_words = len(tail_words)
            buf.append(para)
            buf_words += pw

        if buf:
            text_rem = "\n\n".join(buf)
            if c_idx > 0 and len(text_rem.split()) < 120 and chunks and chunks[-1]["doc_id"] == doc["doc_id"]:
                # Merge tiny trailing tail into previous chunk of same doc
                merged = chunks[-1]["text"] + "\n\n" + text_rem
                wc = len(merged.split())
                chunks[-1]["text"] = merged
                chunks[-1]["word_count"] = wc
                chunks[-1]["est_tokens"] = int(round(wc * EST_TOKENS_PER_VIET_WORD))
            else:
                _emit(text_rem)

    return chunks


def build_stats_and_report(
    docs: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    book_counters: dict[str, BookCounters],
    out_dir: Path,
) -> dict[str, Any]:
    by_book_docs: dict[str, list[dict[str, Any]]] = {}
    by_book_chunks: dict[str, list[dict[str, Any]]] = {}
    for d in docs:
        by_book_docs.setdefault(d["book_id"], []).append(d)
    for c in chunks:
        by_book_chunks.setdefault(c["book_id"], []).append(c)

    book_meta = {
        "VPO_01": {
            "title": "Hán Văn Tinh Túy (Lãng Nhân)",
            "source_type": "CV04 Aligned TSV (25 works, 1,177 rows) + Tiểu dẫn/Tiểu sử prose",
        },
        "VPO_02": {
            "title": "Thể Loại Từ Việt Nam Thời Trung Đại (Phạm Văn Ánh)",
            "source_type": "PyMuPDF embedded text (p.6–135) + CV04 Aligned TSV (179 works, 2,254 rows)",
        },
        "VPO_03": {
            "title": "Thơ Văn Lý – Trần Tập II, Quyển Thượng (Nguyễn Huệ Chi chủ biên)",
            "source_type": "CV04 Aligned TSV (340 works, 6,126 rows) + deduplicated bios/notes + p.25 clean",
        },
    }

    per_book: dict[str, Any] = {}
    for bid in ["VPO_01", "VPO_02", "VPO_03"]:
        cnt = book_counters[bid]
        bdocs = by_book_docs.get(bid, [])
        bchunks = by_book_chunks.get(bid, [])
        total_est_tok = sum(c["est_tokens"] for c in bchunks)
        avg_cw = round(sum(c["word_count"] for c in bchunks) / max(1, len(bchunks)), 1)
        per_book[bid] = {
            **book_meta[bid],
            **asdict(cnt),
            "num_docs": len(bdocs),
            "num_chunks": len(bchunks),
            "est_tokens_total": total_est_tok,
            "avg_chunk_words": avg_cw,
        }

    total_est_tokens = sum(c["est_tokens"] for c in chunks)
    total_clean_words = sum(book_counters[b].clean_words for b in per_book)
    stats = {
        "corpus_version": "cv04_aligned",
        "config": {
            "est_tokens_per_viet_word": EST_TOKENS_PER_VIET_WORD,
            "target_chunk_words": 820,
            "target_overlap_words": 70,
        },
        "books": per_book,
        "total": {
            "num_books": 3,
            "aligned_works": sum(book_counters[b].aligned_works for b in per_book),
            "aligned_rows": sum(book_counters[b].aligned_rows for b in per_book),
            "num_docs": len(docs),
            "num_chunks": len(chunks),
            "clean_words": total_clean_words,
            "clean_chars": sum(book_counters[b].clean_chars for b in per_book),
            "est_tokens_total": total_est_tokens,
            "avg_chunk_words": round(sum(c["word_count"] for c in chunks) / max(1, len(chunks)), 1),
            "avg_chunk_est_tokens": round(total_est_tokens / max(1, len(chunks)), 1),
            "min_chunk_words": min(c["word_count"] for c in chunks),
            "max_chunk_words": max(c["word_count"] for c in chunks),
            "total_dropped_lines": sum(book_counters[b].dropped_lines for b in per_book),
            "total_deduped_ocr_lines": sum(book_counters[b].deduped_ocr_lines for b in per_book),
            "total_cleaned_artifacts": sum(book_counters[b].cleaned_artifacts for b in per_book),
        },
    }

    (out_dir / "corpus_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    t = stats["total"]
    md_lines = [
        "# Báo Cáo Tiền Xử Lý Ngữ Liệu Vi-HanNom-RAG (Chuẩn Dóng Hàng CV04)",
        "",
        "## 1. Kiến trúc tích hợp ngữ liệu",
        "- **Lớp song song 4 cột đã hiệu đính bản in (`04_dong_hang/VPO_0X_parallel.tsv`):** **9.557 dòng dóng hàng** trên **544 tác phẩm** (`12.199` bản sửa ô theo ảnh scan, `0` cờ lệch Hán–Âm, `0` dồn đoạn), trình bày sạch theo cấu trúc *Tiêu đề + Phiên âm Hán–Việt + Dịch nghĩa + Dịch thơ*.",
        "- **Lớp khảo chứng học thuật không trùng lặp:** giữ trọn Tiểu dẫn & Tiểu sử (`VPO_01`), Phần 1–2 lý luận & khảo biện (`VPO_02`, trích đa nền tảng bằng PyMuPDF), Tiểu sử & Khảo đính/Chú thích (`VPO_03` + bản dịch sạch trang 25) đã khử dòng trùng với bảng dóng hàng.",
        "",
        "## 2. Thống kê quy mô ngữ liệu",
        "",
        "| Bộ sách | Nguồn tích hợp | Tác phẩm dóng hàng | Dòng dóng hàng | Docs | Chunks | Từ sạch | Tokens (~1.45×) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for bid in ["VPO_01", "VPO_02", "VPO_03"]:
        b = per_book[bid]
        md_lines.append(
            f"| **{bid}** | {b['source_type']} | {b['aligned_works']} | {b['aligned_rows']:,} | "
            f"{b['num_docs']} | {b['num_chunks']} | {b['clean_words']:,} | {b['est_tokens_total']:,} |"
        )
    md_lines.extend([
        f"| **Tổng cộng** | **3 bộ sách (CV04 Aligned)** | **{t['aligned_works']}** | **{t['aligned_rows']:,}** | "
        f"**{t['num_docs']}** | **{t['num_chunks']}** | **{t['clean_words']:,}** | **{t['est_tokens_total']:,}** |",
        "",
        f"- **Chunking:** TB `{t['avg_chunk_words']}` từ/chunk (`~{t['avg_chunk_est_tokens']}` tokens), min `{t['min_chunk_words']}`, max `{t['max_chunk_words']}`.",
        f"- **Khử nhiễu & trùng lặp:** loại `{t['total_dropped_lines']:,}` dòng header/số trang, khử `{t['total_deduped_ocr_lines']:,}` dòng OCR trùng với TSV dóng hàng sạch, lọc `{t['total_cleaned_artifacts']:,}` cụm ký tự rác.",
    ])
    (out_dir / "DATA_REPORT.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0: Preprocess CV04 aligned dataset into TagRAG corpus.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/van_tho_han_viet"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--chunk-words", type=int, default=820)
    parser.add_argument("--overlap-words", type=int, default=70)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    docs_1, cnt_1 = build_vpo_01(args.data_dir)
    docs_2, cnt_2 = build_vpo_02(args.data_dir)
    docs_3, cnt_3 = build_vpo_03(args.data_dir)

    all_docs = docs_1 + docs_2 + docs_3
    chunks = chunk_documents(all_docs, chunk_words=args.chunk_words, overlap_words=args.overlap_words)

    with (args.out_dir / "corpus_docs.jsonl").open("w", encoding="utf-8") as f:
        for d in all_docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    with (args.out_dir / "corpus_chunks.jsonl").open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    stats = build_stats_and_report(
        docs=all_docs,
        chunks=chunks,
        book_counters={"VPO_01": cnt_1, "VPO_02": cnt_2, "VPO_03": cnt_3},
        out_dir=args.out_dir,
    )
    print("Stage 0 preprocessing (CV04 aligned) completed successfully.")
    print(json.dumps(stats["total"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
