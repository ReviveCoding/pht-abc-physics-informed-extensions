# v11 Claim Matrix

| Claim | Status | Evidence | Boundary |
|---|---|---|---|
| A load-OOD-shielded GBDT gate reduces the declared synthetic high-noise error | Supported | Noisy RMSE 12.7871 to 8.0482; 10/10 seeds improve; load-OOD branches are exactly unchanged | Synthetic noise mechanism and fixed expert set |
| A simple noise threshold is the preferred universal gate | Not supported | Noisy RMSE is strong, but ID RMSE worsens from 3.3223 to 3.5991 | Use only as a noise diagnostic or specialist trigger |
| ID-only NMS selector transfers physics gains to shift | Not supported | It selects the residual incumbent and produces no shift improvement | Declared-regime selector is diagnostic only |
| Declared NMS selector reduces range and joint scene loss | Supported as diagnostic | Range 0.04242 to 0.03325; joint 0.05850 to 0.03550 | It uses declared development regimes, not unknown-shift evidence |
| Metric-depth outer scaling is more efficient than fixed scale under range and joint shift | Supported | Range area 6.56 to 2.85, joint 9.40 to 3.11 with near-target coverage | Joint area remains slightly above 3 and group coverage is not universal |
| One PDE initializer is best for all tolerances and query types | Not supported | Cold wins loose tolerance, learned/POD win strict known-mode, previous-query helps random-field paths | Manufactured 16,384-DOF problem family |
| Learned/POD starts can accelerate strict certified solves | Supported on declared regions | ID strict speedup about 2.64x; shift 1e-8 about 2.32x; zero bound violations | Strict 1e-12 includes explicit uncertified endpoints |
| Rank-cost or myopic VOI uniquely improves the UQ policy | Not supported | Cheapest, shortest, rank, and myopic make identical decisions and outcomes | Passive synthetic cohort setup |
| The v11 C-MAPSS proxy identifies one universal best method | Not supported | Winners vary by subset and corruption: LSTM, GRU, XGBoost, PHT proxy, and gate each win slices | One fixed fit per subset; proxy is not the published PHT reproduction |
| The v11 C-MAPSS proxy reproduces the published PHT method | Not supported | The real-data code is a new health-proxy pipeline | Report as proxy only |
| v11 establishes BDD100K superiority | Not tested | No approved local data bundle was available | No BDD100K claim |
