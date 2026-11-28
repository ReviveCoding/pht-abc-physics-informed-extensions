# Changelog

## v0.9.0-research

Private research staging release.

Highlights:

- Tri-regime physical-health clock routing
- Physical-posterior residual correction for RUL prediction
- Group-aware selective error ranking
- Bias-conditional ABC localization correction
- Matched-group outer localization calibration
- Learned sparse-PDE warm starts with QoI certificates
- Ceiling-aware follow-up policies
- Deadline-aware operational routing with final expiry checks

Validation snapshot:

- 215 cumulative tests passed
- Source unchanged during the integrated run
- Zero PDE QoI-bound violations and uncertified stops
- Zero UQ contract violations
- Zero harmful or expired operational commits

This release remains synthetic and is not a full C-MAPSS, BDD100K, or general PDE benchmark.
