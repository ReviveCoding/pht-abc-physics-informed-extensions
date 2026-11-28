# v10 Preserved Negative Results

1. The primary ID-only tri-regime residual correction did not beat tri-regime on macro RMSE.
2. Standard sequence models beat physics-clock methods in the high-noise condition, although they were much weaker under load OOD.
3. A generic ID-only residual GBR was a stronger post-NMS baseline than the physics range/bias switch.
4. Declared-shift-assisted residual models were very strong but are not fair unknown-OOD baselines.
5. Adaptive outer scaling did not beat fixed-width scaling consistently, and joint-shift area remained above 3.
6. Under identical QoI stopping, learned warm start was slower than cold start on ID and ordinary shift.
7. UQ rank-cost was not uniquely better than cheapest-first or shortest-effort.
8. Real-data smoke was not executed because the required datasets were unavailable in the runtime.
