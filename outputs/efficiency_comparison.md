# Efficiency & Cost Comparison Across Methods

## Table 1 — End-to-End Indexing & Query Efficiency

| Method | Index Time (s) | Index LLM Calls | Index Tokens | Query Avg (s/q) | Query P95 (s) | Query Wall (s) | Avg Ctx Est. Tok | Query LLM Calls | Query Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `zeroshot` | 0.0 | 0 | 0 | 38.584 | 38.974 | 540.9 | 0.0 | 84 | 79,342 |
| `naiverag` | 109.6 | 0 | 0 | 56.147 | 66.980 | 814.1 | 1,899.8 | 84 | 213,550 |
| `lightrag` | 33,125.1 | 1,367 | N/A | 39.106 | 46.493 | 3,285.0 | 2,237.2 | 168 | 326,794 |
| `tagrag_full` | 12,089.8 | 7,426 | 7,220,864 | 64.535 | 74.471 | 936.2 | 3,003.8 | 84 | 258,514 |
| `tagrag_wo_chain` | 12,089.8 | 7,426 | 7,220,864 | 44.217 | 46.750 | 636.9 | 986.8 | 84 | 139,389 |
| `tagrag_wo_fusion` | 12,089.8 | 7,426 | 7,220,864 | 54.163 | 64.352 | 776.7 | 1,849.4 | 84 | 196,142 |
| `tagrag_v1` | 1,178.5 | 819 | 744,653 | 64.568 | 77.318 | 933.9 | 2,923.0 | 84 | 257,673 |
| `tagrag_v2` | 5,090.0 | 3,269 | 3,107,944 | 64.939 | 76.263 | 938.6 | 3,004.6 | 84 | 259,230 |

> *Note (`lightrag`):* Index time (`33,125.1s`) and LLM calls (`1,367`) are cumulative across the initial 429-chunk session (v3) and the 114-chunk resume session (v4). Exact index token count (`1,152,354`) was logged only for the resumed v4 session (`315` calls), so total index tokens are marked `N/A`.

## Table 2 — TagRAG 3-Round Incremental Update Scaling

| Round | Chunks Total (+Added) | $|V_o|$ | $|V_d|$ | $|E_d|$ | New Fused | Resummarized | Unchanged Skipped | Reuse Rate | Elapsed (s) | LLM Calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v1 (+VPO_01)` | 47 (+47) | 295 | 477 | 500 | 477 | 0 | 0 | — | 1,178.5 | 819 |
| `v2 (+VPO_02)` | 220 (+173) | 1,219 | 1,682 | 1,796 | 1,205 | 74 | 403 | 84.49% | 3,911.5 | 2,450 |
| `v3 (+VPO_03)` | 543 (+323) | 2,724 | 3,637 | 3,935 | 1,955 | 187 | 1,495 | 88.88% | 6,999.8 | 4,157 |
