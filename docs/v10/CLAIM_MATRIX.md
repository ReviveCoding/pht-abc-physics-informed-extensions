# v10 Claim Matrix

| Claim | Status | Evidence | Boundary |
|---|---|---|---|
| Tri-regime outperforms standard sequence baselines on the declared synthetic macro average | Supported | Ten confirmation seeds and paired statistics | Synthetic only; noisy regime favors standard models |
| ID-only residual correction improves tri-regime | Not supported | Macro RMSE is slightly worse | Declared-shift-assisted correction is diagnostic only |
| Physics-aware ABC switch improves WBF, ABC, global fusion, and ID-only generic residual in point IoU | Supported | Ten-seed macro and worst-regime IoU | Generic residual has better NMS scene loss |
| Learned warm start accelerates Newton under equal QoI stopping | Not supported | Cold-QoI is faster on ID and ordinary shift | Warm start improves final accuracy but not time |
| Rank-cost is uniquely superior | Not supported | Cheapest/shortest-effort tie in v10 | Keep simplest equivalent policy |
| q80 offers a strong utility/reliability tradeoff | Supported | Highest mean net value with low miss | Group-level SLAs still require adequate samples |
| Full real-data superiority | Not tested | Data availability gate failed | No C-MAPSS or BDD100K claim |
