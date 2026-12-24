# Efficiency & Cost Comparison Across Methods

## Table 1 — End-to-End Indexing & Query Efficiency

| Method | Index Time (s) | Index LLM Calls | Index Tokens | Query Avg (s/q) | Query P95 (s) | Query Wall (s) | Avg Ctx Est. Tok | Query LLM Calls | Query Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `zeroshot` | 0.0 | 0 | 0 | 38.584 | 38.974 | 540.9 | 0.0 | 84 | 79,342 |
| `naiverag` | 147.6 | 0 | 0 | 67.561 | 88.180 | 973.2 | 2,573.1 | 84 | 259,358 |
| `lightrag` | 40,853.2 | 1,840 | N/A | 40.453 | 47.956 | 3,398.1 | 2,233.8 | 168 | 332,290 |
| `tagrag_full` | 15,543.2 | 9,710 | 9,454,713 | 64.520 | 79.760 | 934.7 | 2,938.6 | 84 | 253,962 |
| `tagrag_wo_chain` | 15,543.2 | 9,710 | 9,454,713 | 44.589 | 46.805 | 642.2 | 999.2 | 84 | 139,712 |
| `tagrag_wo_fusion` | 15,543.2 | 9,710 | 9,454,713 | 52.879 | 62.136 | 756.3 | 1,706.0 | 84 | 187,457 |
| `tagrag_v1` | 1,417.1 | 968 | 900,725 | 65.638 | 75.273 | 947.7 | 3,036.1 | 84 | 261,201 |
| `tagrag_v2` | 6,018.2 | 3,855 | 3,685,611 | 64.139 | 75.758 | 922.2 | 2,960.1 | 84 | 253,061 |

> *Note (`lightrag`):* Index time (`40,853.2s`) and LLM calls (`1,840`) are cumulative across resumed sessions indexing `746` chunks (prior sessions: `1,724` calls / `38,324.4s`; final resumed session: `116` calls). Exact index token count (`431,325`) was logged only for the final resumed session, so total index tokens are marked `N/A`.

## Table 2 — TagRAG 3-Round Incremental Update Scaling

| Round | Chunks Total (+Added) | $|V_o|$ | $|V_d|$ | $|E_d|$ | New Fused | Resummarized | Unchanged Skipped | Reuse Rate | Elapsed (s) | LLM Calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v1 (+VPO_01)` | 63 (+63) | 362 | 543 | 579 | 543 | 0 | 0 | — | 1,417.1 | 968 |
| `v2 (+VPO_02)` | 281 (+218) | 1,454 | 1,942 | 2,085 | 1,399 | 89 | 454 | 83.61% | 4,601.1 | 2,887 |
| `v3 (+VPO_03)` | 746 (+465) | 3,575 | 4,675 | 5,066 | 2,733 | 268 | 1,674 | 86.20% | 9,525.0 | 5,855 |
