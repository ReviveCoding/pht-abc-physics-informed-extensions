# PHT and ABC Physics-Informed Extensions

Private research repository for reliability-first physics-informed extensions of Physical Health Timestep prognostics and ABC bounding-box localization.

## Current research snapshot

This repository tracks the v0.9 synthetic research preview, including:

- Tri-regime physical-health clock routing
- Physical-posterior residual correction for RUL prediction
- Selective error ranking and abstention
- Bias-conditional ABC localization correction
- Calibrated asymmetric outer localization regions
- Learned warm starts with QoI-certified sparse PDE solves
- Ceiling-aware follow-up policies and deadline-aware decisions

## Validation status

- 215 cumulative tests passed
- Development, calibration, and confirmation seed pools are separated
- Zero PDE QoI-bound violations and uncertified stops
- Zero UQ contract violations
- Zero harmful or expired operational commits

## Scope and claim boundaries

This is a private synthetic research preview. It is not yet a reproduction of the complete published PHT LSTM benchmark, a full C-MAPSS study, a full BDD100K detector benchmark, a production safety certification, or a general neural PDE solver benchmark.

## Repository status

Private staging repository. The source-first research snapshot and reproducibility materials will be organized under this repository before any public release decision.
