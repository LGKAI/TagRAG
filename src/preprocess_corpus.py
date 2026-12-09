#!/usr/bin/env python3
"""Preprocess and segment the 3 Sino-Vietnamese literary works into a clean
Vietnamese RAG corpus aligned with TagRAG's chunking setup.

Outputs written to data/processed/:
  - corpus_docs.jsonl
  - corpus_chunks.jsonl
  - corpus_stats.json
  - DATA_REPORT.md
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Constants & Configuration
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

# Punctuation/symbols that commonly appear in corrupted Han glyphs inside PDF text layers
CORRUPT_GLYPH_CHARS = set("^&#~|=+*$%@\\/`_□■◆●○▪▫¤§†‡°")

# Vietnamese vowel check (ASCII + Vietnamese accented vowels)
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
}


@dataclass
class CleaningCounters:
    raw_pages: int = 0
    kept_pages: int = 0
    raw_chars: int = 0
    clean_chars: int = 0
    raw_words: int = 0
    clean_words: int = 0
    dropped_lines: int = 0
    cleaned_artifacts: int = 0


# ---------------------------------------------------------------------------
# Text Normalization & Noise Filtering
# ---------------------------------------------------------------------------

def normalize_unicode(text: str) -> str:
    """Normalize text to NFC and strip invisible control/replacement characters."""
    text = unicodedata.normalize("NFC", text)
    # Remove object replacement character, zero-width spaces, BOM, soft hyphen
    text = re.sub(r"[\ufffc\u200b-\u200f\ufeff\u00ad□■▪▫]", " ", text)
    # Remove other ASCII control chars except newline and tab
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    # Remove CJK / Han characters if any remain inline (keep Vietnamese corpus clean)
    text = re.sub(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]+", " ", text)
    return text


def is_running_header_or_pagenum(line: str) -> bool:
    """Return True if a line is a standalone page number, roman numeral, or running header."""
    s = line.strip()
    if not s:
        return True
    for pat in RUNNING_HEADER_PATTERNS:
        if pat.match(s):
            return True
    # Pure punctuation / digits / OCR symbol noise like '11%:11111' or '---'
    alnum_viet = re.findall(r"[A-Za-zÀ-ỹ]", s)
    if len(alnum_viet) == 0:
        return True
    # Very short non-word symbol bursts like 'Lin' at y=1 or '3' or 'IX'
    if len(s) <= 4 and not VIET_VOWEL_RE.search(s):
        return True
    return False


def _has_corrupt_glyph_signature(token: str) -> bool:
    """Heuristic detector for PDF-encoded Han characters turned into Latin+symbol gibberish."""
    if any(ch in CORRUPT_GLYPH_CHARS for ch in token):
        return True
    core = token.strip(".,;:!?\"'“”‘’()[]{}<>-–—")
    if not core:
        return False
    # Preserve valid library call numbers, dates, and pure numbers
    if re.match(r"^[\d.,\-–/:]+$", core) or re.match(r"^[A-Za-z]{1,4}v?\.\d+$", core):
        return False
    # Mixing digits and Vietnamese/non-ASCII letters (e.g., '1Ễ', '4ẦS', '4Ơ')
    if any(c.isdigit() for c in core) and any(ord(c) > 127 for c in core):
        return True
    # Apostrophe inside a short uppercase/diacritic burst like "À'J"
    if "'" in core and any(ord(c) > 127 for c in core) and any(c.isupper() for c in core):
        return True

    letters = [c for c in core if c.isalpha()]
    if len(letters) >= 2:
        # Lowercase letter immediately followed by uppercase letter (e.g., 'tỂO', 'ãEt')
        if any(letters[i].islower() and letters[i + 1].isupper() for i in range(len(letters) - 1)):
            return True
        # Multiple uppercase letters mixed with lowercase letters (e.g., 'ỊỊtỂO', 'tỂO')
        upper_count = sum(1 for c in letters if c.isupper())
        lower_count = sum(1 for c in letters if c.islower())
        if upper_count >= 2 and lower_count >= 1 and "." not in core:
            return True
        # Repeated identical uppercase rare Vietnamese diacritic (e.g., 'ỊỊ', 'ẪẪ')
        if any(letters[i] == letters[i + 1] and letters[i].isupper() and ord(letters[i]) > 127 for i in range(len(letters) - 1)):
            return True
    return False


def clean_pdf_glyph_artifacts(text: str, counters: CleaningCounters) -> str:
    """Clean parenthesized and standalone corrupted Han-glyph noise from PDF text layers (VPO_02)."""
    # 1. Remove parenthesized/bracketed blocks only when the whole block is pure Han-glyph gibberish
    def _paren_repl(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if not inner:
            counters.cleaned_artifacts += 1
            return ""
        toks = inner.split()
        # Only strip the entire (...) if every non-numeric token is corrupted (keep e.g. '(^^oM - Hoạ bài...)')
        alpha_toks = [t for t in toks if any(c.isalpha() or c in CORRUPT_GLYPH_CHARS for c in t)]
        if alpha_toks and all(_has_corrupt_glyph_signature(t) for t in alpha_toks):
            counters.cleaned_artifacts += 1
            return ""
        return match.group(0)

    text = re.sub(r"\(([^()]{1,60})\)", _paren_repl, text)
    text = re.sub(r"\[([^\[\]]{1,60})\]", _paren_repl, text)

    # 2. Clean remaining corrupted tokens line by line while preserving surrounding Vietnamese prose
    cleaned_lines = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if is_running_header_or_pagenum(s):
            counters.dropped_lines += 1
            continue
        tokens = s.split()
        kept_tokens = []
        for tok in tokens:
            if _has_corrupt_glyph_signature(tok):
                counters.cleaned_artifacts += 1
                # Preserve opening/closing paren if the corrupt token was attached to valid prose inside parens
                if tok.startswith("(") and not tok.endswith(")"):
                    kept_tokens.append("(")
                elif tok.endswith(")") and not tok.startswith("("):
                    kept_tokens.append(")")
                continue
            kept_tokens.append(tok)
        new_line = " ".join(kept_tokens)
        new_line = re.sub(r"\(\s*[-–—,:]?\s*", "(", new_line)
        new_line = re.sub(r"\s*\)", ")", new_line)
        new_line = re.sub(r"\(\s*\)", "", new_line)
        new_line = re.sub(r"\s+([.,;:!?])", r"\1", new_line)
        new_line = re.sub(r"\s{2,}", " ", new_line).strip()
        if new_line and not is_running_header_or_pagenum(new_line):
            cleaned_lines.append(new_line)
        else:
            counters.dropped_lines += 1
    return "\n".join(cleaned_lines)


def _is_ocr_noise_token(tok: str) -> bool:
    """Detect inline VietOCR garbage tokens caused by misreading Han glyphs inside Vietnamese prose."""
    core = tok.strip(".,;:!?\"'“”‘’()[]-–—")
    if not core:
        return False
    if core in VIET_ACRONYM_WHITELIST or ROMAN_NUMERAL_RE.match(core):
        return False
    # Preserve standard numbers/dates like 10-VII-1218, 1226, (34)
    if re.match(r"^\d+([\-/.]\w+)*$", core):
        return False
    if any(ch in CORRUPT_GLYPH_CHARS for ch in tok):
        return True
    # Single or 2-letter uppercase consonant-only clusters like BR, XK, PX, Bp, R, F, E
    if len(core) <= 3 and re.match(r"^[A-ZĐÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÉÈẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴ][A-Za-z]*$", core):
        if not VIET_VOWEL_RE.search(core):
            return True
    # Impossible mixed-case or stray symbol combinations like 'rấk', 'Ák', '10-VJI-1218'
    if re.match(r"^[A-ZÀ-Ỹ][a-z]{0,2}$", core) and len(core) == 2 and core.isupper():
        if not VIET_VOWEL_RE.search(core):
            return True
    return False


def clean_ocr_line(line: str, counters: CleaningCounters) -> str:
    """Clean inline OCR noise bursts (e.g., 'BR XK.', 'PX F E', 'Ák XE') from VietOCR lines."""
    tokens = line.strip().split()
    if not tokens:
        return ""

    # Identify runs of >=2 suspicious short tokens or isolated symbol-corrupted tokens
    noise_flags = [_is_ocr_noise_token(t) for t in tokens]
    kept = []
    i = 0
    while i < len(tokens):
        if any(ch in CORRUPT_GLYPH_CHARS for ch in tokens[i]):
            counters.cleaned_artifacts += 1
            i += 1
            continue
        if noise_flags[i]:
            # Check if part of a burst of >=2 noise/short-caps tokens
            j = i
            while j < len(tokens) and (
                noise_flags[j]
                or (len(tokens[j].strip(".,;:")) <= 2 and tokens[j].strip(".,;:").isupper())
            ):
                j += 1
            if j - i >= 2:
                counters.cleaned_artifacts += (j - i)
                i = j
                continue
            # Also drop isolated single non-vowel uppercase consonant token (e.g. 'R.', 'F')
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
    """Final light whitespace & empty-line cleanup."""
    lines = [re.sub(r"\s{2,}", " ", l).strip() for l in text.splitlines()]
    lines = [l for l in lines if l]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Book 1: CV04_VPO_01 (Hán Văn Tinh Túy - Lãng Nhân)
# ---------------------------------------------------------------------------

def extract_vpo_01(data_dir: Path) -> tuple[list[dict[str, Any]], CleaningCounters]:
    ocr_path = data_dir / "CV04_VPO_01" / "02_ocr_tho" / "ocr_results.jsonl"
    records = [json.loads(line) for line in ocr_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    records.sort(key=lambda r: r.get("page_num", 0))

    counters = CleaningCounters(raw_pages=len(records))
    pages: list[dict[str, Any]] = []

    for rec in records:
        pg = rec.get("page_num", 0)
        layout = rec.get("layout_summary", {})
        mode = layout.get("layout_mode", "")
        raw_items = rec.get("viet_items", [])
        raw_page_text = "\n".join(it.get("text", "") for it in raw_items if isinstance(it, dict))
        counters.raw_chars += len(raw_page_text)
        counters.raw_words += len(raw_page_text.split())

        lines_out: list[str] = []
        if mode == "interlinear_3line_even_page" and layout.get("dich_nghia_lines"):
            # Use clean Vietnamese prose translation lines directly; avoids interleaved Han-Viet glosses
            for ln in layout["dich_nghia_lines"]:
                ln_norm = normalize_unicode(ln).strip()
                if not ln_norm or is_running_header_or_pagenum(ln_norm):
                    counters.dropped_lines += 1
                    continue
                ln_clean = clean_ocr_line(ln_norm, counters)
                if ln_clean:
                    lines_out.append(ln_clean)
        else:
            sorted_items = sorted(
                [it for it in raw_items if isinstance(it, dict)],
                key=lambda it: (it.get("box_xyxy", [0, 0, 0, 0])[1], it.get("box_xyxy", [0, 0, 0, 0])[0]),
            )
            for it in sorted_items:
                y_top = it.get("box_xyxy", [0, 999, 0, 999])[1]
                conf = it.get("confidence", 1.0)
                txt = normalize_unicode(it.get("text", "")).strip()
                if not txt:
                    continue
                # Skip top running headers / page numbers (y < 85)
                if y_top < 85 and (is_running_header_or_pagenum(txt) or (txt.isupper() and len(txt.split()) <= 7)):
                    counters.dropped_lines += 1
                    continue
                if conf < 0.45 and len(re.findall(r"[A-Za-zÀ-ỹ]", txt)) < 4:
                    counters.dropped_lines += 1
                    continue
                if is_running_header_or_pagenum(txt):
                    counters.dropped_lines += 1
                    continue
                txt_clean = clean_ocr_line(txt, counters)
                if txt_clean:
                    lines_out.append(txt_clean)

        page_text = clean_prose_block("\n".join(lines_out))
        if page_text:
            counters.kept_pages += 1
            counters.clean_chars += len(page_text)
            counters.clean_words += len(page_text.split())
            pages.append({"page_num": pg, "mode": mode, "text": page_text})

    # Segment into work-level documents using odd_title_page boundaries that have a real title/intro
    docs: list[dict[str, Any]] = []
    current_pages: list[dict[str, Any]] = []
    current_title = "Tác phẩm mở đầu"

    def _flush_vpo1():
        if not current_pages:
            return
        full_text = "\n\n".join(p["text"] for p in current_pages)
        if len(full_text.split()) < 40 and docs:
            # Merge tiny trailing fragment into previous doc
            docs[-1]["text"] += "\n\n" + full_text
            docs[-1]["page_end"] = current_pages[-1]["page_num"]
            return
        docs.append({
            "doc_id": f"VPO_01_doc_{len(docs)+1:03d}",
            "book_id": "VPO_01",
            "book_title": "Hán Văn Tinh Túy (Lãng Nhân)",
            "section": current_title,
            "page_start": current_pages[0]["page_num"],
            "page_end": current_pages[-1]["page_num"],
            "text": full_text,
        })

    for p in pages:
        first_lines = p["text"].splitlines()[:3]
        has_tieu_dan = any("TIỂU DẪN" in l.upper() for l in p["text"].splitlines()[:6])
        is_new_work = p["mode"] == "odd_title_page" and (has_tieu_dan or (len(first_lines) >= 2 and first_lines[0].isupper()))
        if is_new_work and current_pages and sum(len(x["text"].split()) for x in current_pages) >= 120:
            _flush_vpo1()
            current_pages = []
            # Pick Vietnamese title (usually 2nd line if 1st is Hán-Việt, or 1st line)
            cand = first_lines[1] if len(first_lines) >= 2 and first_lines[1].isupper() else first_lines[0]
            current_title = cand[:100]
        elif not current_pages and first_lines:
            cand = first_lines[1] if len(first_lines) >= 2 and first_lines[1].isupper() else first_lines[0]
            current_title = cand[:100]
        current_pages.append(p)
    _flush_vpo1()

    return docs, counters


# ---------------------------------------------------------------------------
# Book 2: CV04_VPO_02 (Thể Loại Từ Việt Nam Thời Trung Đại - Phạm Văn Ánh)
# ---------------------------------------------------------------------------

def extract_pdf_pages_via_pdfkit(pdf_path: Path, start_page_1idx: int, end_page_1idx: int) -> list[dict[str, Any]]:
    """Extract embedded PDF text layer via macOS PDFKit (JXA osascript) without external Python deps."""
    jxa_script = f"""
ObjC.import("Foundation");
ObjC.import("PDFKit");

var url = $.NSURL.fileURLWithPath({json.dumps(str(pdf_path))});
var doc = $.PDFDocument.alloc.initWithURL(url);
var n = doc.pageCount;
var startIdx = Math.max(0, {start_page_1idx - 1});
var endIdx = Math.min(n - 1, {end_page_1idx - 1});
var out = [];
for (var i = startIdx; i <= endIdx; i++) {{
    var s = doc.pageAtIndex(i).string;
    var u = (s && !s.isNil()) ? ObjC.unwrap(s) : "";
    out.push({{page_num: i + 1, text: u ? u : ""}});
}}
console.log(JSON.stringify(out));
"""
    proc = subprocess.run(
        ["osascript", "-l", "JavaScript", "-e", jxa_script],
        capture_output=True,
        text=True,
        check=True,
    )
    # osascript logs console.log to stderr on macOS JXA, or stdout depending on OS version; check both
    raw = proc.stdout.strip() or proc.stderr.strip()
    # Find JSON array start in case Foundation/XPC prints warning lines before JSON
    idx = raw.find("[{")
    if idx == -1:
        raise RuntimeError(f"PDFKit extraction produced unexpected output: {raw[:300]}")
    data, _ = json.JSONDecoder().raw_decode(raw[idx:])
    return data


def extract_vpo_02(data_dir: Path) -> tuple[list[dict[str, Any]], CleaningCounters]:
    pdf_path = data_dir / "Thể loại từ VN thời trung đại.pdf"
    # Pages 6..544 exclude cover/TOC (1..5), Appendix 2 statistical tables (545..551),
    # Appendix 3 Han facsimile images (552..604), Bibliography (605..625), Index (626..645).
    raw_pages = extract_pdf_pages_via_pdfkit(pdf_path, 6, 544)
    counters = CleaningCounters(raw_pages=len(raw_pages))

    cleaned_pages: list[dict[str, Any]] = []
    for rp in raw_pages:
        pg = rp["page_num"]
        raw_txt = rp["text"]
        counters.raw_chars += len(raw_txt)
        counters.raw_words += len(raw_txt.split())

        norm = normalize_unicode(raw_txt)
        cleaned = clean_pdf_glyph_artifacts(norm, counters)
        cleaned = clean_prose_block(cleaned)
        if cleaned:
            counters.kept_pages += 1
            counters.clean_chars += len(cleaned)
            counters.clean_words += len(cleaned.split())
            cleaned_pages.append({"page_num": pg, "text": cleaned})

    # Segment VPO_02 into logical sections + author/thematic blocks (~10-20 pages each)
    # Major parts known from PDF inspection:
    # 6-7: Lời nói đầu
    # 8-77: Phần một: Từ - Khái niệm, đặc điểm và thể loại từ tại Đông Á
    # 78-133: Phần hai: Tác giả, tác phẩm từ Việt Nam thời trung đại
    # 134-526: Phần ba: Tuyển tập từ Việt Nam thời trung đại
    # 527-544: Phụ lục 1: Các tác phẩm có tính chất từ luận của Miên Trinh
    def _part_name(pg: int) -> str:
        if pg <= 7:
            return "Lời nói đầu"
        if pg <= 77:
            return "Phần một: Khái niệm, đặc điểm và thể loại từ tại Đông Á"
        if pg <= 133:
            return "Phần hai: Khảo biện tác giả, tác phẩm từ Việt Nam thời trung đại"
        if pg <= 526:
            return "Phần ba: Tuyển tập từ Việt Nam thời trung đại"
        return "Phụ lục 1: Các tác phẩm có tính chất từ luận của Miên Trinh"

    author_hdr_re = re.compile(r"^[A-ZÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚĂĐĨŨƠƯẠ-Ỹ\s]{5,}\s*\(\d{3,4}.*\)$")
    subsec_re = re.compile(r"^(Chương\s+[IVX\d]+|\d+\.\d+\.?\s+[A-ZÀ-Ỹ])", re.I)

    docs: list[dict[str, Any]] = []
    cur_pages: list[dict[str, Any]] = []
    cur_part = ""
    cur_sub = ""

    def _flush_vpo2():
        if not cur_pages:
            return
        full_text = "\n\n".join(p["text"] for p in cur_pages)
        section_label = f"{cur_part} — {cur_sub}" if cur_sub and cur_sub != cur_part else cur_part
        docs.append({
            "doc_id": f"VPO_02_doc_{len(docs)+1:03d}",
            "book_id": "VPO_02",
            "book_title": "Thể Loại Từ Việt Nam Thời Trung Đại (Phạm Văn Ánh)",
            "section": section_label[:120],
            "page_start": cur_pages[0]["page_num"],
            "page_end": cur_pages[-1]["page_num"],
            "text": full_text,
        })

    for p in cleaned_pages:
        pg = p["page_num"]
        part = _part_name(pg)
        lines = p["text"].splitlines()
        new_sub = None
        for ln in lines[:4]:
            if author_hdr_re.match(ln) or subsec_re.match(ln):
                new_sub = ln.strip()
                break

        cur_words = sum(len(x["text"].split()) for x in cur_pages)
        should_split = False
        if cur_pages and part != cur_part:
            should_split = True
        elif cur_pages and new_sub and cur_words >= 1200:
            should_split = True
        elif cur_pages and cur_words >= 4500:
            should_split = True

        if should_split:
            _flush_vpo2()
            cur_pages = []
            cur_sub = new_sub or ""
        elif not cur_pages:
            cur_sub = new_sub or ""
        elif new_sub and not cur_sub:
            cur_sub = new_sub

        cur_part = part
        cur_pages.append(p)

    _flush_vpo2()
    return docs, counters


# ---------------------------------------------------------------------------
# Book 3: CV04_VPO_03 (Thơ Văn Lý - Trần Tập II, Quyển Thượng)
# ---------------------------------------------------------------------------

def extract_vpo_03(data_dir: Path) -> tuple[list[dict[str, Any]], CleaningCounters]:
    ocr_path = data_dir / "CV04_VPO_03" / "02_ocr_tho" / "ocr_results.jsonl"
    supp_path = data_dir / "CV04_VPO_03" / "01_nguon" / "bai_03_thien_tong_chi_nam_tu_dich_nghia.txt"

    records = [json.loads(line) for line in ocr_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    counters = CleaningCounters(raw_pages=len(records) + 1)

    page_map: dict[int, dict[str, Any]] = {}
    for rec in records:
        pg = rec.get("page_num", 0)
        raw_items = rec.get("viet_items", [])
        raw_page_text = "\n".join(it.get("text", "") for it in raw_items if isinstance(it, dict))
        counters.raw_chars += len(raw_page_text)
        counters.raw_words += len(raw_page_text.split())

        sorted_items = sorted(
            [it for it in raw_items if isinstance(it, dict)],
            key=lambda it: (it.get("box_xyxy", [0, 0, 0, 0])[1], it.get("box_xyxy", [0, 0, 0, 0])[0]),
        )

        lines_out: list[str] = []
        for it in sorted_items:
            y_top = it.get("box_xyxy", [0, 999, 0, 999])[1]
            conf = it.get("confidence", 1.0)
            txt = normalize_unicode(it.get("text", "")).strip()
            if not txt:
                continue
            # Top running headers & page numbers sit at y_top < 65
            if y_top < 65 and (is_running_header_or_pagenum(txt) or len(txt) <= 25):
                counters.dropped_lines += 1
                continue
            if conf < 0.42 and len(re.findall(r"[A-Za-zÀ-ỹ]", txt)) < 4:
                counters.dropped_lines += 1
                continue
            if is_running_header_or_pagenum(txt):
                counters.dropped_lines += 1
                continue
            txt_clean = clean_ocr_line(txt, counters)
            if txt_clean:
                lines_out.append(txt_clean)

        page_text = clean_prose_block("\n".join(lines_out))
        if page_text:
            counters.kept_pages += 1
            counters.clean_chars += len(page_text)
            counters.clean_words += len(page_text.split())
            page_map[pg] = {"page_num": pg, "text": page_text}

    # Insert supplementary clean translation for blank PDF page 25 (Thiền Tông Chỉ Nam Tự)
    if supp_path.exists():
        supp_raw = supp_path.read_text(encoding="utf-8")
        counters.raw_chars += len(supp_raw)
        counters.raw_words += len(supp_raw.split())
        supp_clean = clean_prose_block(normalize_unicode(supp_raw))
        if supp_clean:
            counters.kept_pages += 1
            counters.clean_chars += len(supp_clean)
            counters.clean_words += len(supp_clean.split())
            page_map[25] = {
                "page_num": 25,
                "text": "THIỀN TÔNG CHỈ NAM TỰ (Bổ sung phần dịch nghĩa)\n" + supp_clean,
            }

    pages = [page_map[k] for k in sorted(page_map)]

    # Segment into author / section documents (detect author biography headers or cap ~4,500 words)
    author_start_re = re.compile(r"^[A-ZÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚĂĐĨŨƠƯẠ-Ỹ\s]{4,35}$")
    year_span_re = re.compile(r"\(?\d{3,4}\s*[\-–?]\s*\d{3,4}\)?")

    docs: list[dict[str, Any]] = []
    cur_pages: list[dict[str, Any]] = []
    cur_section = "TRẦN CẢNH (THÁI TÔNG, 1218–1277)"

    def _flush_vpo3():
        if not cur_pages:
            return
        full_text = "\n\n".join(p["text"] for p in cur_pages)
        docs.append({
            "doc_id": f"VPO_03_doc_{len(docs)+1:03d}",
            "book_id": "VPO_03",
            "book_title": "Thơ Văn Lý – Trần Tập II, Quyển Thượng (Nguyễn Huệ Chi chủ biên)",
            "section": cur_section[:120],
            "page_start": cur_pages[0]["page_num"],
            "page_end": cur_pages[-1]["page_num"],
            "text": full_text,
        })

    for p in pages:
        lines = p["text"].splitlines()
        detected_author = None
        if len(lines) >= 2:
            l0, l1 = lines[0].strip(), lines[1].strip()
            l2 = lines[2].strip() if len(lines) > 2 else ""
            if (
                author_start_re.match(l0)
                and not any(k in l0 for k in ["DỊCH NGHĨA", "DỊCH THƠ", "PHIÊN ÂM", "CHÚ THÍCH", "LỜI BÀN", "KHẢO ĐÍNH"])
                and (year_span_re.search(l1) or year_span_re.search(l2))
            ):
                detected_author = f"{l0} ({l1})" if year_span_re.search(l1) else l0

        cur_words = sum(len(x["text"].split()) for x in cur_pages)
        if cur_pages and ((detected_author and cur_words >= 1200) or cur_words >= 5000):
            _flush_vpo3()
            cur_pages = []
            if detected_author:
                cur_section = detected_author
            else:
                cur_section = f"{cur_section.split(' (phần')[0]} (trang {p['page_num']}+)"
        elif detected_author and not cur_pages:
            cur_section = detected_author

        cur_pages.append(p)

    _flush_vpo3()
    return docs, counters


# ---------------------------------------------------------------------------
# Chunking (Aligned with TagRAG chunk_size=1200 tokens, overlap=100 tokens)
# ---------------------------------------------------------------------------

def split_sentences_or_lines(text: str) -> list[str]:
    """Split text into sentence-like / line units without breaking mid-sentence."""
    units: list[str] = []
    for para in text.split("\n\n"):
        for line in para.splitlines():
            line = line.strip()
            if not line:
                continue
            # If a prose line is very long, split gently at sentence boundaries
            if len(line.split()) > 120:
                parts = re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-Ỹ\"“])", line)
                units.extend(p.strip() for p in parts if p.strip())
            else:
                units.append(line)
    return units


def chunk_documents(
    docs: list[dict[str, Any]],
    chunk_words: int = 820,
    overlap_words: int = 70,
) -> list[dict[str, Any]]:
    """Chunk documents into overlapping blocks targeting ~1,200 tokens with ~100-token overlap."""
    chunks: list[dict[str, Any]] = []
    for doc in docs:
        units = split_sentences_or_lines(doc["text"])
        if not units:
            continue

        # Handle case where a single unit exceeds chunk_words by slicing words safely
        expanded_units: list[str] = []
        for u in units:
            w = u.split()
            if len(w) > chunk_words:
                for start in range(0, len(w), chunk_words - overlap_words):
                    expanded_units.append(" ".join(w[start:start + chunk_words]))
            else:
                expanded_units.append(u)

        idx = 0
        doc_chunk_idx = 0
        while idx < len(expanded_units):
            cur_units: list[str] = []
            cur_wc = 0
            j = idx
            while j < len(expanded_units):
                uwc = len(expanded_units[j].split())
                if cur_units and cur_wc + uwc > chunk_words:
                    break
                cur_units.append(expanded_units[j])
                cur_wc += uwc
                j += 1

            chunk_text = "\n".join(cur_units).strip()
            wc = len(chunk_text.split())
            if wc > 0:
                doc_chunk_idx += 1
                chunks.append({
                    "chunk_id": f"{doc['doc_id']}_c{doc_chunk_idx:03d}",
                    "doc_id": doc["doc_id"],
                    "book_id": doc["book_id"],
                    "book_title": doc["book_title"],
                    "section": doc["section"],
                    "page_range": f"{doc['page_start']}-{doc['page_end']}",
                    "text": chunk_text,
                    "word_count": wc,
                    "char_count": len(chunk_text),
                    "est_tokens": round(wc * EST_TOKENS_PER_VIET_WORD),
                })

            if j >= len(expanded_units):
                break

            # Step back from j to retain ~overlap_words for the next chunk
            ov_wc = 0
            next_idx = j
            while next_idx > idx + 1 and ov_wc < overlap_words:
                next_idx -= 1
                ov_wc += len(expanded_units[next_idx].split())
            idx = next_idx if next_idx > idx else j

    return chunks


# ---------------------------------------------------------------------------
# Stats & Report Generation
# ---------------------------------------------------------------------------

def build_stats_and_report(
    docs: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    book_counters: dict[str, CleaningCounters],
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
            "source_type": "VietOCR + layout_summary (375 pages)",
        },
        "VPO_02": {
            "title": "Thể Loại Từ Việt Nam Thời Trung Đại (Phạm Văn Ánh)",
            "source_type": "PDF embedded text layer (pages 6–544 / 645)",
        },
        "VPO_03": {
            "title": "Thơ Văn Lý – Trần Tập II, Quyển Thượng (Nguyễn Huệ Chi chủ biên)",
            "source_type": "VietOCR (795 pages) + page 25 clean text supplement",
        },
    }

    per_book: dict[str, Any] = {}
    for bid in ["VPO_01", "VPO_02", "VPO_03"]:
        cnt = book_counters[bid]
        bdocs = by_book_docs.get(bid, [])
        bchunks = by_book_chunks.get(bid, [])
        total_est_tok = sum(c["est_tokens"] for c in bchunks)
        avg_cw = round(sum(c["word_count"] for c in bchunks) / max(1, len(bchunks)), 1)
        retention = round(100.0 * cnt.clean_words / max(1, cnt.raw_words), 2)
        per_book[bid] = {
            **book_meta[bid],
            **asdict(cnt),
            "word_retention_pct": retention,
            "num_docs": len(bdocs),
            "num_chunks": len(bchunks),
            "est_tokens_total": total_est_tok,
            "avg_chunk_words": avg_cw,
        }

    total_est_tokens = sum(c["est_tokens"] for c in chunks)
    total_clean_words = sum(book_counters[b].clean_words for b in per_book)
    total_raw_words = sum(book_counters[b].raw_words for b in per_book)
    stats = {
        "config": {
            "est_tokens_per_viet_word": EST_TOKENS_PER_VIET_WORD,
            "target_chunk_words": 820,
            "target_overlap_words": 70,
        },
        "books": per_book,
        "total": {
            "num_books": 3,
            "raw_pages": sum(book_counters[b].raw_pages for b in per_book),
            "kept_pages": sum(book_counters[b].kept_pages for b in per_book),
            "num_docs": len(docs),
            "num_chunks": len(chunks),
            "raw_words": total_raw_words,
            "clean_words": total_clean_words,
            "word_retention_pct": round(100.0 * total_clean_words / max(1, total_raw_words), 2),
            "clean_chars": sum(book_counters[b].clean_chars for b in per_book),
            "est_tokens_total": total_est_tokens,
            "avg_chunk_words": round(sum(c["word_count"] for c in chunks) / max(1, len(chunks)), 1),
            "avg_chunk_est_tokens": round(total_est_tokens / max(1, len(chunks)), 1),
            "min_chunk_words": min(c["word_count"] for c in chunks),
            "max_chunk_words": max(c["word_count"] for c in chunks),
            "total_dropped_lines": sum(book_counters[b].dropped_lines for b in per_book),
            "total_cleaned_artifacts": sum(book_counters[b].cleaned_artifacts for b in per_book),
        },
        "reference_baseline_ultradomain_mix": {
            "num_docs": 61,
            "num_chunks": 579,
            "tokens": 619009,
        },
    }

    (out_dir / "corpus_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Sample excerpts (1 per book)
    samples = {}
    for bid in ["VPO_01", "VPO_02", "VPO_03"]:
        bchunks = by_book_chunks.get(bid, [])
        pick = bchunks[min(2, len(bchunks) - 1)] if bchunks else None
        samples[bid] = pick["text"][:450].strip() + "..." if pick else ""

    t = stats["total"]
    md_lines = [
        "# Báo cáo Tiền xử lý & Thống kê Ngữ liệu Tiếng Việt (TagRAG Corpus)",
        "",
        "## 1. Tổng quan nguồn dữ liệu & Pipeline làm sạch",
        "- **VPO_01 (*Hán Văn Tinh Túy* — Lãng Nhân)**: Khai thác từ `02_ocr_tho/ocr_results.jsonl` (375 trang). Dùng trực tiếp `layout_summary.dich_nghia_lines` cho các trang song ngữ 3 dòng để tránh lẫn phiên âm đứt đoạn, kết hợp tiểu dẫn, dịch thơ và tiểu sử đã lọc running header.",
        "- **VPO_02 (*Thể Loại Từ Việt Nam Thời Trung Đại* — Phạm Văn Ánh)**: Khai thác trực tiếp lớp text nhúng sạch từ PDF gốc (trang 6–544 gồm *Lời nói đầu*, *Phần 1–3*, *Phụ lục 1*); loại bỏ bìa/mục lục (1–5), bảng thống kê Phụ lục 2 (545–551), ảnh Hán văn Phụ lục 3 (552–604), tài liệu tham khảo & chỉ mục (605–645); lọc các cụm ký tự Hán bị lỗi font trong ngoặc và ký hiệu nhiễu.",
        "- **VPO_03 (*Thơ Văn Lý – Trần Tập II, Quyển Thượng* — Nguyễn Huệ Chi chủ biên)**: Khai thác từ `02_ocr_tho/ocr_results.jsonl` (795 trang) kết hợp bổ sung bản dịch nghĩa sạch trang 25 (*Thiền tông chỉ nam tự*); lọc running header, số trang, dòng OCR độ tin cậy quá thấp và các cụm ký tự in hoa vô nghĩa do VietOCR đọc nhầm chữ Hán.",
        "",
        "## 2. Bảng thống kê quy mô dữ liệu (So sánh với TagRAG UltraDomain Mix)",
        "",
        "| Tập dữ liệu | Nguồn trích xuất | Trang giữ lại | Số Docs | Số Chunks | Từ thô | Từ sau làm sạch | Tỷ lệ giữ (%) | Tokens ước tính (~1.45×) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for bid in ["VPO_01", "VPO_02", "VPO_03"]:
        b = per_book[bid]
        md_lines.append(
            f"| **{bid}** ({b['title'].split(' (')[0]}) | {b['source_type']} | "
            f"{b['kept_pages']}/{b['raw_pages']} | {b['num_docs']} | {b['num_chunks']} | "
            f"{b['raw_words']:,} | {b['clean_words']:,} | {b['word_retention_pct']}% | {b['est_tokens_total']:,} |"
        )
    md_lines.extend([
        f"| **Tổng cộng (Vi-HanNom-RAG)** | **3 tác phẩm cổ điển** | **{t['kept_pages']}/{t['raw_pages']}** | **{t['num_docs']}** | **{t['num_chunks']}** | "
        f"**{t['raw_words']:,}** | **{t['clean_words']:,}** | **{t['word_retention_pct']}%** | **{t['est_tokens_total']:,}** |",
        "| *Tham chiếu: UltraDomain Mix (TagRAG)* | *18 lĩnh vực (tiếng Anh)* | *-* | *61* | *579* | *-* | *-* | *-* | *619,009* |",
        "",
        "## 3. Thống kê Chunking & Làm sạch nhiễu",
        f"- **Tham số chunking**: Target `~820` từ/chunk (`~1,189` tokens, khớp `chunk_size=1200` trong paper TagRAG), overlap `~70` từ (`~101` tokens).",
        f"- **Độ dài thực tế**: Trung bình `{t['avg_chunk_words']}` từ/chunk (`~{t['avg_chunk_est_tokens']}` tokens); min `{t['min_chunk_words']}` từ, max `{t['max_chunk_words']}` từ.",
        f"- **Nhiễu đã loại bỏ**: `{t['total_dropped_lines']:,}` dòng running header / số trang / rác thuần ký tự, và `{t['total_cleaned_artifacts']:,}` cụm ký tự Hán lỗi font hoặc cụm OCR rác nội dòng.",
        "- **Hạn chế còn tồn tại (đưa vào Section 5 & Error Analysis)**: `VPO_01` và `VPO_03` vẫn còn rải rác lỗi dấu thanh tiếng Việt do VietOCR (ví dụ: nhầm `Tông` thành `Tòng`, `Phật` thành `Phát`, sai dấu hỏi/ngã ở tên riêng ít gặp). Đây là phép thử thực tế tốt để đánh giá khả năng tổng hợp & khử nhiễu ở mức *Knowledge Summary* của TagRAG so với *NaiveRAG*.",
        "",
        "## 4. Mẫu dữ liệu sau làm sạch",
    ])
    for bid in ["VPO_01", "VPO_02", "VPO_03"]:
        md_lines.extend([
            f"### {bid} — {per_book[bid]['title']}",
            "```text",
            samples[bid],
            "```",
            "",
        ])

    (out_dir / "DATA_REPORT.md").write_text("\n".join(md_lines), encoding="utf-8")
    return stats


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess 3 Sino-Vietnamese books into TagRAG corpus.")
    parser.add_argument("--data-dir", type=Path, default=Path("/Users/khoa/study/nam_3_ky_1/nlp/LAB/lab_cki/data"))
    parser.add_argument("--out-dir", type=Path, default=Path("/Users/khoa/study/nam_3_ky_1/nlp/LAB/lab_cki/data/processed"))
    parser.add_argument("--chunk-words", type=int, default=820)
    parser.add_argument("--overlap-words", type=int, default=70)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    docs_1, cnt_1 = extract_vpo_01(args.data_dir)
    docs_2, cnt_2 = extract_vpo_02(args.data_dir)
    docs_3, cnt_3 = extract_vpo_03(args.data_dir)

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

    print("Preprocessing completed successfully.")
    print(json.dumps(stats["total"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
