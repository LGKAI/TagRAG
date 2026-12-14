#!/usr/bin/env python3
"""Zero-dependency OpenAI-compatible LLM client and deterministic offline MockLLMClient.

Works seamlessly with local Kaggle vLLM, Ollama, OpenAI, OpenRouter, or Groq endpoints
configured in config.json (plus optional env overrides: LLM_BASE_URL, LLM_API_KEY, LLM_MODEL).
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable


@dataclass
class LLMStats:
    total_calls: int = 0
    failed_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_latency_sec: float = 0.0


def load_config(config_path: str | Path = "config.json") -> dict[str, Any]:
    """Load shared JSON config and apply optional environment overrides."""
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    llm_cfg = cfg.setdefault("llm", {})
    if os.environ.get("LLM_BASE_URL"):
        llm_cfg["base_url"] = os.environ["LLM_BASE_URL"]
    if os.environ.get("LLM_BASE_URLS"):
        llm_cfg["base_urls"] = [u.strip() for u in os.environ["LLM_BASE_URLS"].split(",") if u.strip()]
    if os.environ.get("LLM_API_KEY"):
        llm_cfg["api_key"] = os.environ["LLM_API_KEY"]
    if os.environ.get("LLM_MODEL"):
        llm_cfg["model"] = os.environ["LLM_MODEL"]
    if os.environ.get("LLM_CONCURRENCY"):
        llm_cfg["concurrency"] = int(os.environ["LLM_CONCURRENCY"])
    if os.environ.get("LLM_TIMEOUT_SEC"):
        llm_cfg["timeout_sec"] = float(os.environ["LLM_TIMEOUT_SEC"])
    return cfg


def strip_thinking_tags(text: str) -> str:
    """Defensively remove <think>...</think> blocks if emitted by reasoning models."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


class OpenAICompatibleClient:
    """Thread-safe OpenAI-compatible /chat/completions client using Python stdlib only."""

    def __init__(self, llm_config: dict[str, Any]) -> None:
        self.base_url = llm_config["base_url"].rstrip("/")
        raw_urls = llm_config.get("base_urls")
        if raw_urls and isinstance(raw_urls, list):
            cleaned_urls = [str(u).strip().rstrip("/") for u in raw_urls if str(u).strip()]
            self.base_urls = cleaned_urls or [self.base_url]
        else:
            self.base_urls = [self.base_url]
        self.api_key = llm_config.get("api_key", "EMPTY")
        self.model = llm_config["model"]
        self.temperature = float(llm_config.get("temperature", 0.6))
        self.top_p = float(llm_config.get("top_p", 0.95))
        self.max_tokens = int(llm_config.get("max_tokens", 1024))
        self.enable_thinking = bool(llm_config.get("enable_thinking", False))
        self.concurrency = int(llm_config.get("concurrency", 8))
        self.timeout_sec = float(llm_config.get("timeout_sec", 120))
        self.max_retries = int(llm_config.get("max_retries", 4))

        self._lock = threading.Lock()
        self._rr_counter = 0
        self._stats = LLMStats()

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            return asdict(self._stats)

    def reset_stats(self) -> None:
        with self._lock:
            self._stats = LLMStats()

    def complete(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        structured_choices: list[str] | None = None,
    ) -> str:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
        }
        # Qwen3 vLLM servers support disabling chain-of-thought thinking cleanly via chat_template_kwargs
        if not self.enable_thinking and "qwen3" in self.model.lower():
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        if structured_choices:
            payload["structured_outputs"] = {"choice": structured_choices}
        body = json.dumps(payload).encode("utf-8")
        with self._lock:
            ep = self.base_urls[self._rr_counter % len(self.base_urls)]
            self._rr_counter += 1
        url = f"{ep}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                req = urllib.request.Request(url, data=body, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                dt = time.perf_counter() - t0
                content = raw["choices"][0]["message"]["content"] or ""
                usage = raw.get("usage", {})
                with self._lock:
                    self._stats.total_calls += 1
                    self._stats.total_latency_sec += dt
                    self._stats.prompt_tokens += int(usage.get("prompt_tokens", 0))
                    self._stats.completion_tokens += int(usage.get("completion_tokens", 0))
                return strip_thinking_tags(content)
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
                if isinstance(exc, urllib.error.HTTPError):
                    try:
                        err_body = exc.read().decode("utf-8", errors="replace")[:500]
                    except Exception:
                        err_body = ""
                    last_err = RuntimeError(f"HTTP {exc.code}: {err_body or exc.reason}")
                    if exc.code not in (429, 500, 502, 503, 504):
                        break
                else:
                    last_err = exc
                if attempt < self.max_retries:
                    time.sleep(min(2.0 ** attempt, 16.0))

        with self._lock:
            self._stats.total_calls += 1
            self._stats.failed_calls += 1
        raise RuntimeError(f"LLM request failed after {self.max_retries + 1} attempts: {last_err}")

    def batch_complete(
        self,
        prompts: list[str],
        system_prompt: str | None = None,
        concurrency: int | None = None,
        on_item: Callable[[int, str], None] | None = None,
        max_tokens: int | None = None,
    ) -> list[str]:
        """Run prompts concurrently while preserving order and invoking optional per-item callback."""
        if not prompts:
            return []
        workers = max(1, min(concurrency or self.concurrency, len(prompts)))
        results: list[str] = [""] * len(prompts)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            future_map = {
                pool.submit(self.complete, p, system_prompt, None, max_tokens): idx
                for idx, p in enumerate(prompts)
            }
            for fut in as_completed(future_map):
                idx = future_map[fut]
                out = fut.result()
                results[idx] = out
                if on_item is not None:
                    on_item(idx, out)
        return results


class MockLLMClient:
    """Deterministic offline mock LLM matching TagRAG Appendix C delimiters.

    Includes deliberate OCR diacritic collisions (e.g., TRẦN THÁI TÒNG vs TRẦN THÁI TÔNG)
    and a reverse hierarchical edge case to verify OCR merging and DAG cycle prevention.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stats = LLMStats()
        self._counter = 0

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            return asdict(self._stats)

    def reset_stats(self) -> None:
        with self._lock:
            self._stats = LLMStats()
            self._counter = 0

    def complete(self, prompt: str, system_prompt: str | None = None, **_: Any) -> str:
        with self._lock:
            self._counter += 1
            idx = self._counter
            self._stats.total_calls += 1
            self._stats.prompt_tokens += max(20, len(prompt.split()))
            self._stats.total_latency_sec += 0.001

        if "keyword_name" in prompt or "Trích xuất các từ khóa trọng tâm" in prompt:
            out = self._mock_extract(prompt, idx)
        elif "domain_name" in prompt and "Tên object tag:" in prompt:
            out = self._mock_chain(prompt)
        elif "—Tóm tắt cũ—" in prompt:
            out = self._mock_resummarize(prompt)
        elif "—Chuỗi domain tag—" in prompt:
            out = self._mock_fusion(prompt)
        else:
            out = "Đây là câu trả lời mô phỏng dựa trên ngữ cảnh tri thức phân cấp được truy xuất."

        with self._lock:
            self._stats.completion_tokens += max(10, len(out.split()))
        return out

    def batch_complete(
        self,
        prompts: list[str],
        system_prompt: str | None = None,
        concurrency: int | None = None,
        on_item: Callable[[int, str], None] | None = None,
        max_tokens: int | None = None,
    ) -> list[str]:
        results: list[str] = []
        for idx, p in enumerate(prompts):
            out = self.complete(p, system_prompt=system_prompt, max_tokens=max_tokens)
            results.append(out)
            if on_item is not None:
                on_item(idx, out)
        return results

    def _mock_extract(self, prompt: str, idx: int) -> str:
        real_section = prompt.split("—Dữ liệu thực tế—")[-1].lower()
        if "tử-sản" in real_section or "tử sản" in real_section or "bác mừng ta" in real_section:
            return (
                '("keyword"<|>TRỊNH TỬ SẢN<|>NHÂN VẬT<|>Chính trị gia nước Trịnh bàn về phép trị dân kết hợp khoan và mãnh.)##\n'
                '("keyword"<|>CHÍNH SÁCH KHOAN VÀ MÃNH<|>KHÁI NIỆM<|>Nguyên tắc điều hành lấy khoan hòa làm gốc nhưng dùng nghiêm minh để răn đe.)##\n'
                '("keyword"<|>TRẦN THÁI TÔNG<|>NHÂN VẬT<|>Hoàng đế đầu triều Trần quan tâm đến đạo trị nước và Thiền học.)##\n'
                '("relationship"<|>TRỊNH TỬ SẢN<|>CHÍNH SÁCH KHOAN VÀ MÃNH<|>Trịnh Tử Sản dặn con về sự cân bằng giữa khoan và mãnh khi trị nước.)<|COMPLETE|>'
            )
        if "thể loại từ" in real_section or "khúc tử từ" in real_section or "điền từ" in real_section or "ngô chân lưu" in real_section:
            return (
                '("keyword"<|>THỂ LOẠI TỪ<|>THỂ LOẠI<|>Thể loại văn học câu dài ngắn bắt nguồn từ nhạc yến Trung Quốc.)##\n'
                '("keyword"<|>Ỷ THANH ĐIỀN TỪ<|>KHÁI NIỆM<|>Phương pháp sáng tác dựa vào âm điệu có sẵn để điền lời từ.)##\n'
                '("keyword"<|>NGÔ CHÂN LƯU<|>NHÂN VẬT<|>Khuông Việt đại sư, tác giả bài từ đầu tiên được ghi nhận ở Việt Nam.)##\n'
                '("relationship"<|>THỂ LOẠI TỪ<|>Ỷ THANH ĐIỀN TỪ<|>Thể loại từ ban đầu được sáng tác theo nguyên tắc ỷ thanh điền từ.)<|COMPLETE|>'
            )
        # VPO_03 / general fallback — deliberately inject OCR variant 'TRẦN THÁI TÒNG' on odd calls
        king_tag = "TRẦN THÁI TÒNG" if idx % 2 == 1 else "TRẦN THÁI TÔNG"
        return (
            f'("keyword"<|>{king_tag}<|>NHÂN VẬT<|>Vua Trần Cảnh, tác giả Thiền tông chỉ nam tự và các bài kệ Thiền học.)##\n'
            '("keyword"<|>THIỀN TÔNG LÝ TRẦN<|>TƯ TƯỞNG<|>Dòng tư tưởng Phật giáo nhập thế dung hòa với Nho học thời Lý–Trần.)##\n'
            '("keyword"<|>AM THANH PHONG<|>ĐỊA DANH<|>Nơi tu hành của tăng Đức Sơn được nhắc đến trong thơ Trần Thái Tông.)##\n'
            f'("relationship"<|>{king_tag}<|>THIỀN TÔNG LÝ TRẦN<|>Tác phẩm của Trần Thái Tông phản ánh sâu sắc tinh thần Thiền tông thời Lý–Trần.)<|COMPLETE|>'
        )

    def _mock_chain(self, prompt: str) -> str:
        real_section = prompt.split("—Dữ liệu thực tế—")[-1]
        m = re.search(r"Tên object tag:\s*(.+)", real_section)
        obj = m.group(1).strip().upper() if m else "KHÁI NIỆM"
        if "TỬ SẢN" in obj or "KHOAN" in obj:
            return (
                "VĂN HỌC VÀ TƯ TƯỞNG HÁN–VIỆT TRUNG ĐẠI<:>Kho tri thức Hán–Việt cổ điển.<->"
                "TƯ TƯỞNG CHÍNH TRỊ NHO GIÁO<:>Tư tưởng trị quốc an dân trong cổ văn.<->"
                "ĐẠO TRỊ DÂN<:>Nguyên tắc cầm quyền và ứng xử giữa vua và dân."
                "<|>Object tag minh họa cho tư tưởng trị dân Nho giáo.<|COMPLETE|>"
            )
        if "TỪ" in obj or "CHÂN LƯU" in obj:
            # Deliberately create a reverse edge on NGÔ CHÂN LƯU to verify cycle prevention
            if "CHÂN LƯU" in obj:
                return (
                    "VĂN HỌC VÀ TƯ TƯỞNG HÁN–VIỆT TRUNG ĐẠI<:>Kho tri thức Hán–Việt cổ điển.<->"
                    "NGHỆ THUẬT TỪ ĐIỆU<:>Kỹ thuật điền từ và âm luật trong thể loại từ.<->"
                    "THỂ LOẠI TỪ TRUNG ĐẠI<:>Nghiên cứu nguồn gốc và tác phẩm từ Việt Nam."
                    "<|>Tác giả tiêu biểu gắn với sự khởi đầu thể loại từ.<|COMPLETE|>"
                )
            return (
                "VĂN HỌC VÀ TƯ TƯỞNG HÁN–VIỆT TRUNG ĐẠI<:>Kho tri thức Hán–Việt cổ điển.<->"
                "THỂ LOẠI TỪ TRUNG ĐẠI<:>Nghiên cứu nguồn gốc và tác phẩm từ Việt Nam.<->"
                "NGHỆ THUẬT TỪ ĐIỆU<:>Kỹ thuật điền từ và âm luật trong thể loại từ."
                "<|>Khái niệm cốt lõi thuộc hệ thống thể loại từ.<|COMPLETE|>"
            )
        return (
            "VĂN HỌC VÀ TƯ TƯỞNG HÁN–VIỆT TRUNG ĐẠI<:>Kho tri thức Hán–Việt cổ điển.<->"
            "PHẬT GIÁO VÀ THIỀN HỌC LÝ TRẦN<:>Tư tưởng Thiền tông và thơ văn Phật giáo thời Lý–Trần.<->"
            "TÁC GIẢ VÀ THIỀN SƯ LÝ TRẦN<:>Tiểu sử, thơ kệ và trước tác của các vua, thiền sư."
            "<|>Thực thể thuộc dòng văn học Thiền tông thời Lý–Trần.<|COMPLETE|>"
        )

    def _mock_fusion(self, prompt: str) -> str:
        m = re.search(r"—Chuỗi domain tag—\n(.+)", prompt)
        chain_line = m.group(1).strip() if m else "Lĩnh vực Hán–Việt"
        return (
            f"Tóm tắt tổng hợp cho nhánh ({chain_line}): Hệ thống hóa các khái niệm, nhân vật "
            "và tác phẩm cốt lõi trong kho tư liệu Hán–Việt trung đại, phản ánh sự giao thoa "
            "giữa đạo trị dân Nho giáo, nghệ thuật văn chương cổ điển và tinh thần Thiền tông."
        )

    def _mock_resummarize(self, prompt: str) -> str:
        return (
            "Bản tóm tắt cập nhật tăng dần: Đã hợp nhất tri thức nền tảng cũ với các thực thể, "
            "tác phẩm và dẫn chứng mới bổ sung từ các đầu sách tiếp theo."
        )
