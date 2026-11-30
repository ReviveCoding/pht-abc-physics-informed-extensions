# PHT/ABC Physics-Informed Extensions v10: Standard Baseline Benchmark

## Scope
This is a synthetic benchmark with disjoint training, development, calibration, and ten-seed confirmation pools. It preserves v1-v9 results and compares sanity baselines, standard ML baselines, strong internal baselines, proposed methods, and oracle references. It is not a C-MAPSS or BDD100K result.

## Main findings
- The strongest standard PHT baseline was gru with macro RMSE 4.1077; tri-regime achieved 2.7730.
- The primary ID-only tri-regime residual correction scored 2.8056, slightly worse than tri-regime. The lower 2.4248 declared-shift result is diagnostic only because it used labeled declared shifts.
- The proposed range/bias switch reached macro IoU 0.7726, above the ID-only residual GBR at 0.7483; however the generic residual baseline had lower post-NMS scene loss.
- Under identical QoI stopping, cold-start Newton was faster than learned warm-start Newton on ID and ordinary shift. The earlier speedup was mainly a certificate-stopping effect, not a pure warm-start effect.
- Simple observation policies remained strongest; q80 provided the best average latency utility and q90 provided lower miss risk.

## Claim boundaries
No full C-MAPSS or BDD100K benchmark was executed because the datasets were not available in the isolated runtime. The PHT proxy is not a reproduction of the published three-stage PHT implementation. Declared-shift-assisted results are not primary unknown-shift comparisons.
