# v12 Preserved Negative Results

1. The faithful PHT architecture and preprocessing contracts were implemented, but the C-MAPSS multi-seed numerical reproduction was not run because the approved raw dataset and original repeated-training environment were unavailable.
2. The flat and transparent hierarchical PHT gates improved strongly, but the calibrated regret gate still remained above the expert oracle and did not significantly improve ID RMSE.
3. Leave-one-shift-family-out ABC selection generalized to detection-range shift only; it failed to recover geometry-bias or joint-shift gains.
4. The always-on physics NMS candidate was worse than the generic residual incumbent in range, geometry-bias, and joint-shift regimes.
5. Observable group outer calibration remained slightly inefficient under joint shift, with area above 3 and coverage below 90%.
6. The PDE learned router retained a 1.25% cold-fallback rate and was evaluated on 4,096 DOF, not the v11 16,384-DOF family.
7. The richer-action UQ benchmark had a full-information ceiling of 100%, making it a proof-of-mechanism rather than a realistic field estimate.
8. BDD100K remained data-gated and no BDD100K performance result was produced.
9. The integrated all-module runner exceeded the interactive execution window during the UQ branch; module-level deterministic results, contracts, and hashes were used for the final package.
