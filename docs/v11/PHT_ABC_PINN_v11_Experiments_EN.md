# PHT–ABC Physics-Informed Extensions v11

This private confirmatory release executes ten follow-up studies while preserving v1–v10. The main findings are: a load-OOD-shielded GBDT gate materially reduces synthetic noise error; an ID-only NMS selector does not transfer physics gains, while a declared-regime diagnostic does; metric-depth scaling nearly reaches the 90%/area-3 target; PDE method choice depends strongly on tolerance and query continuity; and simple UQ policies remain sufficient. C-MAPSS is reported as a separate proxy benchmark, while BDD100K remains gated by local data availability.

Synthetic PHT noisy RMSE: tri-regime 12.7871, GBDT gate 8.0482, simple threshold 5.7985 with ID harm. Load-OOD and future-OOD values are exactly shielded.

The practical PDE policy is tolerance-dependent: cold for loose tolerances, learned/POD for strict known-mode queries, previous-query for some random-field and sequential workloads. Bound violations and linear fallbacks are zero, but strict 1e-12 endpoints include explicit uncertified cases.

BDD100K was not executed and no real-data detection claim is made.


The private review branch and reproducible full-source archive were prepared. Extracted-source remote CI was not completed because the connector could not transfer the binary source bundle into the Git checkout; local clean-clone installation and 223 tests passed.
