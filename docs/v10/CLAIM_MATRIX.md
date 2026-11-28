# v10 Claim Matrix

| Claim | Status | Boundary |
|---|---|---|
| Tri-regime outperforms standard sequence baselines on the declared synthetic macro average | Supported | Synthetic only; standard models win the high-noise regime |
| ID-only residual correction improves tri-regime | Not supported | Macro RMSE is slightly worse than tri-regime |
| Declared-shift residual correction improves tri-regime | Diagnostic only | Uses labeled declared shifts and is not a fair unknown-OOD primary result |
| Physics range/bias switching improves WBF, ABC, global fusion, and ID-only residual GBR in point IoU | Supported | ID-only residual GBR remains stronger after NMS |
| Learned warm start accelerates Newton under equal QoI stopping | Not supported | Cold-QoI is faster on ID and ordinary shift |
| Rank-cost is uniquely superior | Not supported | Cheapest-first and shortest-effort tie in the v10 setup |
| q80 provides a strong average utility and reliability tradeoff | Supported | Group-level SLAs still require adequate samples |
| Full C-MAPSS or BDD100K superiority | Not tested | Real-data datasets were unavailable in the isolated runtime |
