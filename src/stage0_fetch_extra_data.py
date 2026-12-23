#!/usr/bin/env python3
"""Fetch, clean, chunk, and strictly verify two open-license Vietnamese extra datasets:
  1. VPO_04 (In-domain extension): Truyền kỳ mạn lục — Nguyễn Dữ (Wikisource Tiếng Việt, Public Domain)
  2. EXT_01 (Cross-domain mini benchmark): Trí tuệ nhân tạo & NLP (Wikipedia Tiếng Việt, CC BY-SA 4.0)

Outputs under data/extra/ (preserving frozen data/processed/ and data/eval/ untouched):
  - data/extra/extra_vpo04_docs.jsonl, data/extra/extra_vpo04_chunks.jsonl
  - data/extra/extra_ext01_docs.jsonl, data/extra/extra_ext01_chunks.jsonl
  - data/extra/extra_stats.json
  - data/extra/extra_report.md
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import time
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

USER_AGENT = "TagRAG-Academic-NLP/1.0 (HCMUS-CS; https://github.com/LGKAI/TagRAG)"
WIKI_STOP_SECTIONS = {
    "xem thêm",
    "tham khảo",
    "liên kết ngoài",
    "chú thích",
    "đọc thêm",
    "nguồn",
    "tài liệu tham khảo",
}

EXT01_TITLES = [
    "Trí tuệ nhân tạo",
    "Học máy",
    "Học sâu",
    "Xử lý ngôn ngữ tự nhiên",
    "Mô hình ngôn ngữ lớn",
    "Mạng nơ-ron nhân tạo",
    "Transformer (mô hình học máy)",
    "Đồ thị tri thức",
    "Truy xuất thông tin",
    "Khai phá dữ liệu",
    "Thị giác máy tính",
    "Học tăng cường",
]

VI_DIACRITIC_RE = re.compile(r"[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]", re.I)


def api_get(host: str, params: dict[str, Any], retries: int = 3) -> dict[str, Any]:
    url = f"https://{host}/w/api.php?" + urllib.parse.urlencode({**params, "format": "json"})
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=20) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_err = exc
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Failed API request to {host}: {last_err}")


def strip_html_to_text(raw_html: str) -> str:
    """Convert MediaWiki rendered HTML to clean plain Vietnamese text."""
    # Drop script, style, table, sup (footnote markers), navigation banners
    s = re.sub(r"<(script|style|table|sup)[^>]*>.*?</\1>", " ", raw_html, flags=re.S | re.I)
    s = re.sub(r"<div[^>]*class=\"[^\"]*(?:ws-header|headertemplate|navigation|toc|mw-editsection)[^\"]*\"[^>]*>.*?</div>", " ", s, flags=re.S | re.I)
    s = re.sub(r"<span[^>]*class=\"[^\"]*mw-editsection[^\"]*\"[^>]*>.*?</span>", " ", s, flags=re.S | re.I)
    # Block breaks -> newline
    s = re.sub(r"</?(p|div|br|h[1-6]|li|blockquote|tr)[^>]*>", "\n", s, flags=re.I)
    # Strip remaining tags
    s = re.sub(r"<[^>]+>", "", s)
    s = html.unescape(s)
    s = unicodedata.normalize("NFC", s)
    # Clean lines
    lines: list[str] = []
    for ln in s.splitlines():
        ln = re.sub(r"\s+", " ", ln).strip()
        if not ln:
            continue
        if ln.startswith("←") or ln.startswith("→") or "Trang trước" in ln or "Trang sau" in ln:
            continue
        if re.fullmatch(r"[\d\[\]\(\)\.\-–—•·]+", ln):
            continue
        lines.append(ln)
    return "\n".join(lines).strip()


def clean_wikipedia_extract(text: str) -> str:
    """Clean plain-text Wikipedia extract, dropping trailing reference sections and stray tags."""
    text = unicodedata.normalize("NFC", text or "")
    text = re.sub(r"</?(?:ref|math|sub|sup|span|div|br)[^>]*>", " ", text, flags=re.I)
    out_lines: list[str] = []
    for ln in text.splitlines():
        stripped = ln.strip()
        m = re.match(r"^={2,}\s*(.+?)\s*={2,}$", stripped)
        if m:
            sec_title = m.group(1).strip().lower()
            if sec_title in WIKI_STOP_SECTIONS:
                break
            out_lines.append(m.group(1).strip())
            continue
        if stripped:
            out_lines.append(re.sub(r"\s+", " ", stripped))
    return "\n".join(out_lines).strip()


def chunk_document(
    doc: dict[str, Any],
    *,
    target_words: int = 820,
    overlap_words: int = 70,
) -> list[dict[str, Any]]:
    """Split a document into overlapping chunks matching corpus_chunks.jsonl schema."""
    words = doc["text"].split()
    if not words:
        return []
    chunks: list[dict[str, Any]] = []
    step = max(1, target_words - overlap_words)
    idx = 0
    c_num = 1
    while idx < len(words):
        sub = words[idx : idx + target_words]
        if len(sub) < 60 and chunks:
            # Merge tiny trailing fragment into previous chunk
            prev = chunks[-1]
            merged = (prev["text"] + " " + " ".join(sub)).strip()
            wc = len(merged.split())
            prev["text"] = merged
            prev["word_count"] = wc
            prev["char_count"] = len(merged)
            prev["est_tokens"] = int(round(wc * 1.45))
            break
        ctext = " ".join(sub).strip()
        wc = len(sub)
        chunks.append(
            {
                "chunk_id": f"{doc['doc_id']}_c{c_num:03d}",
                "doc_id": doc["doc_id"],
                "book_id": doc["book_id"],
                "book_title": doc["book_title"],
                "section": doc["section"],
                "page_range": doc["page_range"],
                "text": ctext,
                "word_count": wc,
                "char_count": len(ctext),
                "est_tokens": int(round(wc * 1.45)),
                "source_url": doc["source_url"],
                "license": doc["license"],
            }
        )
        c_num += 1
        if idx + target_words >= len(words):
            break
        idx += step
    return chunks


def fetch_vpo04_wikisource() -> list[dict[str, Any]]:
    """Fetch Truyền kỳ mạn lục chapters 1..20 from vi.wikisource.org."""
    docs: list[dict[str, Any]] = []
    for ch in range(1, 21):
        title = f"Truyền kỳ mạn lục/{ch}"
        res = api_get("vi.wikisource.org", {"action": "parse", "page": title, "prop": "text|displaytitle"})
        if "error" in res or "parse" not in res:
            continue
        raw_html = res["parse"]["text"]["*"]
        clean = strip_html_to_text(raw_html)
        if len(clean.split()) < 150:
            continue
        first_line = clean.splitlines()[0][:110]
        section = first_line if len(first_line) > 5 else f"Truyện {ch}"
        url = "https://vi.wikisource.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))
        docs.append(
            {
                "doc_id": f"VPO_04_doc_{len(docs) + 1:03d}",
                "book_id": "VPO_04",
                "book_title": "Truyền Kỳ Mạn Lục (Nguyễn Dữ — bản dịch Trúc Khê, Wikisource)",
                "section": f"Truyện {ch}: {section}",
                "page_start": ch,
                "page_end": ch,
                "page_range": f"ch.{ch}",
                "text": clean,
                "source_url": url,
                "license": "Public Domain (Wikisource Tiếng Việt)",
            }
        )
        time.sleep(0.15)
    return docs


def fetch_ext01_wikipedia() -> list[dict[str, Any]]:
    """Fetch clean Vietnamese AI/NLP articles from vi.wikipedia.org."""
    docs: list[dict[str, Any]] = []
    for title in EXT01_TITLES:
        res = api_get(
            "vi.wikipedia.org",
            {
                "action": "query",
                "titles": title,
                "prop": "extracts",
                "explaintext": 1,
                "redirects": 1,
            },
        )
        pages = res.get("query", {}).get("pages", {})
        for pid, page in pages.items():
            if str(pid) == "-1" or "missing" in page:
                continue
            clean = clean_wikipedia_extract(page.get("extract", ""))
            if len(clean.split()) < 220:
                continue
            real_title = page.get("title", title)
            url = "https://vi.wikipedia.org/wiki/" + urllib.parse.quote(real_title.replace(" ", "_"))
            docs.append(
                {
                    "doc_id": f"EXT_01_doc_{len(docs) + 1:03d}",
                    "book_id": "EXT_01",
                    "book_title": "Vi-AI-NLP Mini Corpus (Wikipedia Tiếng Việt)",
                    "section": real_title,
                    "page_start": len(docs) + 1,
                    "page_end": len(docs) + 1,
                    "page_range": f"art.{len(docs) + 1}",
                    "text": clean,
                    "source_url": url,
                    "license": "CC BY-SA 4.0 (Wikipedia Tiếng Việt)",
                }
            )
        time.sleep(0.15)
    return docs


def verify_dataset(name: str, docs: list[dict[str, Any]], chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """Strict automated data quality & integrity verification."""
    errors: list[str] = []
    if not docs or not chunks:
        errors.append(f"{name}: empty docs or chunks")

    doc_ids = [d["doc_id"] for d in docs]
    chunk_ids = [c["chunk_id"] for c in chunks]
    if len(doc_ids) != len(set(doc_ids)):
        errors.append(f"{name}: duplicate doc_id detected")
    if len(chunk_ids) != len(set(chunk_ids)):
        errors.append(f"{name}: duplicate chunk_id detected")

    # Exact text deduplication check
    hashes = [hashlib.sha256(c["text"].encode("utf-8")).hexdigest() for c in chunks]
    dup_hashes = len(hashes) - len(set(hashes))
    if dup_hashes > 0:
        errors.append(f"{name}: {dup_hashes} duplicate chunk texts detected")

    # Residual HTML / wiki markup check
    markup_hits = sum(1 for c in chunks if re.search(r"<[a-z/][^>]*>|\{\{|\[\[", c["text"], re.I))
    if markup_hits > 0:
        errors.append(f"{name}: {markup_hits} chunks contain residual HTML/wiki markup")

    # Vietnamese diacritic sanity check (> 20% words contain Vietnamese diacritics)
    vi_ratios = []
    for c in chunks:
        ws = c["text"].split()
        if not ws:
            errors.append(f"{name}: empty chunk {c['chunk_id']}")
            continue
        vi_w = sum(1 for w in ws if VI_DIACRITIC_RE.search(w))
        vi_ratios.append(vi_w / len(ws))
    min_vi = min(vi_ratios) if vi_ratios else 0.0
    if min_vi < 0.20:
        errors.append(f"{name}: chunk Vietnamese diacritic ratio too low ({min_vi:.2%})")

    # Pairwise doc Jaccard check (ensure distinct documents)
    doc_sets = [set(re.findall(r"[0-9a-zà-ỹ]{3,}", d["text"].lower())) for d in docs]
    max_jacc = 0.0
    for i in range(len(doc_sets)):
        for j in range(i + 1, len(doc_sets)):
            u = len(doc_sets[i] | doc_sets[j])
            if u:
                max_jacc = max(max_jacc, len(doc_sets[i] & doc_sets[j]) / u)
    if max_jacc > 0.65:
        errors.append(f"{name}: excessive doc overlap (max Jaccard {max_jacc:.4f})")

    total_words = sum(len(d["text"].split()) for d in docs)
    est_tokens = sum(c["est_tokens"] for c in chunks)
    avg_w = sum(c["word_count"] for c in chunks) / max(1, len(chunks))

    return {
        "dataset": name,
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "num_docs": len(docs),
        "num_chunks": len(chunks),
        "total_words": total_words,
        "est_tokens": est_tokens,
        "avg_words_per_chunk": round(avg_w, 1),
        "min_chunk_words": min((c["word_count"] for c in chunks), default=0),
        "max_chunk_words": max((c["word_count"] for c in chunks), default=0),
        "min_vi_diacritic_ratio": round(min_vi, 4),
        "max_doc_jaccard": round(max_jacc, 4),
        "residual_markup_chunks": markup_hits,
        "duplicate_chunks": dup_hashes,
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def write_report(out_dir: Path, stats: dict[str, Any]) -> None:
    v4 = stats["VPO_04"]
    e1 = stats["EXT_01"]
    md = f"""# Báo Cáo Kiểm Chứng Ngữ Liệu Mở Rộng (Stage 6 Extra Data)

> Lưu trữ riêng tại `data/extra/` — **không ghi đè** tập frozen `data/processed/` (543 chunks) của Stage 1–5.

## 1. Bảng Thống Kê & Kiểm Chứng Chất Lượng (`--verify`)

| Tập dữ liệu | Miền & Nguồn mở | Bản quyền | Số Docs | Số Chunks | Tổng từ | Est. Tokens | TB từ/chunk | Tỷ lệ dấu TV min | Max Doc Jaccard | Lỗi Markup / Trùng | Trạng thái |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **`VPO_04`** | *Truyền kỳ mạn lục* (Nguyễn Dữ, Wikisource TV) | Public Domain | {v4['num_docs']} | {v4['num_chunks']} | {v4['total_words']:,} | {v4['est_tokens']:,} | {v4['avg_words_per_chunk']} | {v4['min_vi_diacritic_ratio']:.1%} | {v4['max_doc_jaccard']:.4f} | {v4['residual_markup_chunks']} / {v4['duplicate_chunks']} | **{v4['status']}** |
| **`EXT_01`** | *Trí tuệ nhân tạo & NLP* (Wikipedia TV) | CC BY-SA 4.0 | {e1['num_docs']} | {e1['num_chunks']} | {e1['total_words']:,} | {e1['est_tokens']:,} | {e1['avg_words_per_chunk']} | {e1['min_vi_diacritic_ratio']:.1%} | {e1['max_doc_jaccard']:.4f} | {e1['residual_markup_chunks']} / {e1['duplicate_chunks']} | **{e1['status']}** |

## 2. Giá trị khoa học của 2 tập dữ liệu mới

1. **`VPO_04` (*Truyền kỳ mạn lục* — Nguyễn Dữ):**
   - Cùng miền văn học trung đại Hán–Việt với `VPO_01..03`, dùng trực tiếp để kiểm thử **Incremental Update vòng `v4`** (`v3 → v4`).
   - Kết nối trực tiếp với lỗi trọng tâm đã phát hiện ở Stage 4–5: phân biệt tác gia **Nguyễn Dữ** (thế kỷ XVI, *Truyền kỳ mạn lục*) với **Nguyễn Du** (thế kỷ XVIII–XIX, *Hán Văn Tinh Túy* `VPO_01`).
2. **`EXT_01` (*Vi-AI-NLP Mini Corpus*):**
   - Miền hoàn toàn mới (Khoa học Máy tính / AI / NLP tiếng Việt hiện đại, không có nhiễu OCR), dùng để kiểm thử khả năng **tổng quát hóa đa miền (Cross-Domain Generalization)** của `TagRAG` và `TagRAG-Hybrid v2` với Root Domain `"TRÍ TUỆ NHÂN TẠO VÀ XỬ LÝ NGÔN NGỮ TỰ NHIÊN"`.
"""
    (out_dir / "extra_report.md").write_text(md, encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="Fetch and verify VPO_04 and EXT_01 extra datasets.")
    p.add_argument("--out-dir", type=Path, default=Path("data/extra"))
    p.add_argument("--verify-only", action="store_true", help="Verify existing files in --out-dir without fetching.")
    args = p.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.verify_only:
        v4_docs = [json.loads(l) for l in (out_dir / "extra_vpo04_docs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        v4_chunks = [json.loads(l) for l in (out_dir / "extra_vpo04_chunks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        e1_docs = [json.loads(l) for l in (out_dir / "extra_ext01_docs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        e1_chunks = [json.loads(l) for l in (out_dir / "extra_ext01_chunks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        print("[fetch] Fetching VPO_04 (Truyền kỳ mạn lục) from vi.wikisource.org...", flush=True)
        v4_docs = fetch_vpo04_wikisource()
        v4_chunks = [c for d in v4_docs for c in chunk_document(d)]
        write_jsonl(out_dir / "extra_vpo04_docs.jsonl", v4_docs)
        write_jsonl(out_dir / "extra_vpo04_chunks.jsonl", v4_chunks)

        print("[fetch] Fetching EXT_01 (Vi-AI-NLP) from vi.wikipedia.org...", flush=True)
        e1_docs = fetch_ext01_wikipedia()
        e1_chunks = [c for d in e1_docs for c in chunk_document(d)]
        write_jsonl(out_dir / "extra_ext01_docs.jsonl", e1_docs)
        write_jsonl(out_dir / "extra_ext01_chunks.jsonl", e1_chunks)

    stats = {
        "VPO_04": verify_dataset("VPO_04", v4_docs, v4_chunks),
        "EXT_01": verify_dataset("EXT_01", e1_docs, e1_chunks),
    }
    (out_dir / "extra_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_report(out_dir, stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    if stats["VPO_04"]["status"] != "PASS" or stats["EXT_01"]["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
