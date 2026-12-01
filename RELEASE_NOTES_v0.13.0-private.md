# v0.13.0-private

This private research prerelease connects source, configuration, input identity and measurements for the December 1 follow-up experiments. The November 30 private release remains available under its original tag.

- Synthetic PHT routing reduced harmful switches from 1,696 to 1,344 with a small increase in macro RMSE, from 3.414 to 3.426, over 38,400 cases.
- Correcting the development shift axis reduced paired C-MAPSS gate RMSE from 25.212 to 24.444 across four subsets and 30 training splits. Guarded routing reached 23.153 against HGB at 23.179. The paired interval includes zero.
- ABC point selection reduced NMS loss from 0.04339 to 0.02631 on the held-out synthetic joint shift. Target-specific outer calibration achieved 91.25% scene coverage and a 2.417 mean area ratio on 2,400 fresh scenes.
- Historical BDD100K seven-class AP on 2,498 images was 0.152641 for the detector, 0.149248 for full ABC and 0.153368 for the development-selected blend. Buffered regions covered 90.98% of 2,305 matched images at a 3.282 mean area ratio.
- Across 400 matched PDE case/tolerance pairs, a fixed warm start averaged 6.924 ms per complete request against 8.688 ms cold. The second execution measured 7.658 and 9.633 ms. Each execution certified all 4,800 requests.

The source ZIP includes 241 cumulative regression tests. The evidence archive contains the experiment index, claim matrix, real-data audit, reproduction commands and numerical tables. Two executions matched across 133 deterministic files. The source ZIP and Python distributions contain the runnable programs. The checksum file covers all four downloadable payloads. The original BDD predictions remain an external private input.

[Source and evidence](https://github.com/ReviveCoding/pht-abc-physics-informed-extensions/blob/v0.13.0-private/docs/v13/EVIDENCE.md) · [Claim matrix](https://github.com/ReviveCoding/pht-abc-physics-informed-extensions/blob/v0.13.0-private/docs/v13/CLAIM_MATRIX.md)
