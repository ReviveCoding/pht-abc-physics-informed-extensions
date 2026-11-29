# v11 preserved negative results

1. The simple noise-threshold gate sharply reduced synthetic high-noise RMSE but materially harmed ID performance; it is not the primary gate.
2. The conservative GBDT noise gate protected declared load OOD but recovered only a small fraction of the two-expert oracle gap.
3. ID-only NMS selector training collapsed to the generic residual incumbent and did not recover shift-specific physics gains.
4. NMS-aware shrinkage improved the physics candidate under geometry bias and joint shift but worsened detection-range shift.
5. Declared-regime selector improvements are diagnostic, not unknown-shift primary evidence.
6. Heteroscedastic learned outer scales did not provide reliable matched coverage; the metric-depth scale was the strongest practical candidate but joint-shift area remained slightly above 3.
7. PDE warm starts were not uniformly useful: cold QoI remained best at loose tolerances, and strict 1e-12 targets produced explicit uncertified terminal cases.
8. Rank-cost, shortest-effort, cheapest-first, and myopic VOI again produced identical decisions in the declared passive UQ setup.
9. The C-MAPSS noise gate was not a universal winner. It improved clean FD004 and some short-prefix slices, but LSTM, GRU, XGBoost, or the PHT proxy won other subsets and corruptions.
10. The C-MAPSS PHT proxy is not a faithful reproduction of the published PHT architecture.
11. BDD100K evaluation was not executed because no approved local sequence, annotation, and prediction bundle was available.
