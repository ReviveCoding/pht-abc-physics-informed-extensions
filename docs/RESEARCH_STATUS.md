# Research Status

## Current architecture

The current research stack follows a reliability-first pattern:

1. Strong physics or statistical baseline
2. Limited learned correction
3. Risk-case ranking or applicability checks
4. Calibration or exact certification
5. Explicit fallback and expiry handling

## Current supported conclusions

- Observable OOD-type routing can improve synthetic PHT prediction.
- A bounded correction on a physical posterior can improve synthetic RUL estimates across the declared test conditions.
- Independent temporal geometry cues can improve synthetic geometry-bias correction.
- Learned warm starts with absolute QoI stopping can reduce sparse-PDE solve time in the declared repeated-query setting.
- Rank-cost follow-up and latency-aware routing can improve declared operational objectives.

## Current unsupported conclusions

- General superiority over full C-MAPSS baselines
- General superiority over full BDD100K detector pipelines
- Production safety certification
- Arbitrary distribution-shift coverage
- A general neural PDE solver speedup
