# Báo Cáo Thực Nghiệm Mở Rộng Stage 5 (`data/extra/`: `VPO_04` & `EXT_01`)

## 1. Xây dựng Đồ thị & Mở rộng Tăng dần (`v3 → v4` và `EXT_01`)

- **`VPO_04` (`incremental_v3_to_v4`):** `91` chunks, elapsed `2508.776s`, LLM calls `1384`, `Vo=4010`, `Vd=5209`, `Ed=5652`, `is_valid_dag=True`.
  - Tái sử dụng nút miền `v3 → v4`: **`96.53%`** (giữ nguyên `4513`, tóm tắt lại `162`, thêm mới `534`).
  - Kiểm chứng va chạm `Nguyễn Dữ / Nguyễn Du` khi thêm `VPO_04`: `0` sự kiện mới (`[]`).
- **`EXT_01` (`cross_domain_standalone`):** `59` chunks, elapsed `1454.53s`, LLM calls `982`, `Vo=377`, `Vd=546`, `Ed=619`, `is_valid_dag=True`.

## 2. Lớp 1 — Độ đo Tự động (Group B: `VPO_04` 16 facts + `EXT_01` 12 facts)

### ALL (8 câu / 28 facts)

| Method | ROUGE-L F1 | BERTScore F1 | BGE-M3 Cosine | Lexical KFR | Semantic KFR |
|---|---:|---:|---:|---:|---:|
| `zeroshot` | 0.1328 | 0.8447 | 0.7554 | 82.1% (23/28) | 25.0% (7/28) |
| `naiverag` | 0.1293 | 0.8536 | 0.7914 | 89.3% (25/28) | 46.4% (13/28) |
| `tagrag_full` | 0.1243 | 0.8474 | 0.7706 | 96.4% (27/28) | 32.1% (9/28) |
| `tagrag_hybrid` | 0.1541 | N/A | N/A | 96.4% (27/28) | N/A |

### VPO_04 (4 câu / 16 facts)

| Method | ROUGE-L F1 | BERTScore F1 | BGE-M3 Cosine | Lexical KFR | Semantic KFR |
|---|---:|---:|---:|---:|---:|
| `zeroshot` | 0.0912 | 0.8316 | 0.7079 | 75.0% (12/16) | 12.5% (2/16) |
| `naiverag` | 0.1052 | 0.8422 | 0.7526 | 87.5% (14/16) | 37.5% (6/16) |
| `tagrag_full` | 0.0962 | 0.8344 | 0.7262 | 93.8% (15/16) | 18.8% (3/16) |
| `tagrag_hybrid` | 0.1234 | N/A | N/A | 93.8% (15/16) | N/A |

### EXT_01 (4 câu / 12 facts)

| Method | ROUGE-L F1 | BERTScore F1 | BGE-M3 Cosine | Lexical KFR | Semantic KFR |
|---|---:|---:|---:|---:|---:|
| `zeroshot` | 0.1744 | 0.8579 | 0.8030 | 91.7% (11/12) | 41.7% (5/12) |
| `naiverag` | 0.1535 | 0.8650 | 0.8303 | 91.7% (11/12) | 58.3% (7/12) |
| `tagrag_full` | 0.1524 | 0.8604 | 0.8150 | 100.0% (12/12) | 50.0% (6/12) |
| `tagrag_hybrid` | 0.1849 | N/A | N/A | 100.0% (12/12) | N/A |

## 3. Lớp 2 — Pairwise LLM-as-a-Judge (`qwen14b`, đảo vị trí A/B)

| Cặp so sánh (`A` vs `B`) | ALL (16 câu) | VPO_04 (8 câu) | EXT_01 (8 câu) | Pos. Consistency |
|---|---:|---:|---:|---:|
| `tagrag_full` vs `zeroshot` | **59.38% (6W/7T/3L)** | 62.50% | 56.25% | 56.2% |
| `tagrag_full` vs `naiverag` | **62.50% (6W/8T/2L)** | 68.75% | 56.25% | 50.0% |
| `tagrag_hybrid` vs `tagrag_full` | **53.12% (6W/5T/5L)** | 62.50% | 43.75% | 68.8% |
| `tagrag_hybrid` vs `naiverag` | **40.62% (3W/7T/6L)** | 56.25% | 25.00% | 56.2% |
