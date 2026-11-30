# v12 Faithful PHT Reproduction Scaffold

## Implemented contracts

The scaffold encodes the published three-stage PHT methodology without claiming a completed performance reproduction:

1. Reference units are selected from the longest training trajectories by a declared fraction.
2. Network 1 maps reference-unit sensor and RUL sequences to labeled timestep.
3. The predicted last PHT is propagated backward while preserving the original time intervals:

   `PHT(i,j) = PHT(i,last) - [LT(i,last) - LT(i,j)]`

4. Network 2 maps sensor sequences to PHT without using unknown test RUL.
5. Network 3 maps sensor and inferred PHT sequences to RUL.
6. The engine architecture is encoded as LSTM hidden size 35, dense size 50, dropout 0.5, and scalar output.
7. A capped piecewise-linear RUL target with default cap 120 is provided.

## Files

- `src/pht_abc_pinn_v12/pht_faithful.py`
- `tests/tests_v12/test_v12.py`

## Verification

Unit tests verify reference-unit ordering, exact temporal re-indexing, and the distinct input contracts of the three networks.

## Boundary

This is an architecture and preprocessing scaffold, not a faithful numerical reproduction. Reproduction still requires the approved C-MAPSS raw files, repeated training seeds, the original feature/split protocol, and comparison against the published MATLAB/Simulink results.
