# When to override a reference prediction or solver

Technical report · pht-abc-physics-informed-extensions

The v0.13.0 experiments test a common decision in three settings. A controller can keep a reference estimate or pay for a change. The relevant loss depends on the application. A harmful switch, a missed object after suppression and a slow certified solve have different denominators.

## Health clocks and specialist selection

Over 38,400 synthetic cases from 30 evaluation seeds, a veto reduced harmful switches from 1,696 to 1,344. That is 352 fewer, a relative reduction of 20.75%. Macro RMSE rose from 3.4138 to 3.4260. Both policies retained zero switches in three protected load conditions. Avoiding bad switches also excludes opportunities to improve.

On C-MAPSS, matching the development shift axis to the evaluation problem reduced macro RMSE from 25.2118 to 24.4445. The corrected gate improved 25 of 30 seed means. Guarded routing reached 23.1530 against histogram gradient boosting at 23.1793. The paired interval spans zero. These experiments use a recurrent PHT proxy.

## Localization after suppression

| Evaluation | Reference | Alternative | Interpretation |
| --- | ---: | ---: | --- |
| Synthetic joint shift, NMS loss | 0.04339 | 0.02631 | Point selector trained on separate shifts |
| In-domain NMS loss | 0.00400 | 0.00408 | Small increase |
| BDD100K seven-class AP | 0.152641 | 0.149248 | Full ABC on 2,498 historical images |

The development-selected class blend reached AP 0.153368. A distinct region experiment used calibration examples from the target shift. It covered 2,190 of 2,400 fresh scenes at mean area ratio 2.4171. That result cannot establish region coverage on an unseen shift. On 2,305 matched BDD100K images, coverage was 90.98% at area ratio 3.282. Missed detections are outside this conditional denominator.

## Certified computation and observation cost

At 4,096 degrees of freedom, cold, fixed warm and learned routing averaged 8.688, 6.924 and 14.424 ms per complete request. A second execution measured 9.633 ms cold and 7.658 ms warm. Each execution certified all 4,800 requests. The fixed warm start saved time without requiring the learned decision.

In the separate v0.12 observation simulation, value-aware selection raised shift success from 58.1% to 92.2% at budget ten with heterogeneous actions. This result concerns simulated measurement choice and has no direct latency interpretation.

## Reproduction

Use `python scripts/verify_v13.py` to check the published evidence. Preserve training splits for prognostics, scene membership for localization and matched case/tolerance pairs for solver comparisons. Keep calibration data separate from the scenes on which coverage is scored.

## Source record

- [Project documentation at 5d34947ad](https://github.com/ReviveCoding/pht-abc-physics-informed-extensions/blob/5d34947ad9445d8bd5bead581c9401d22d0c03af/README.md)
- [RELEASE_NOTES_v0.13.0-private.md](https://github.com/ReviveCoding/pht-abc-physics-informed-extensions/blob/5d34947ad9445d8bd5bead581c9401d22d0c03af/RELEASE_NOTES_v0.13.0-private.md)
- [docs/v13/CLAIM_MATRIX.md](https://github.com/ReviveCoding/pht-abc-physics-informed-extensions/blob/5d34947ad9445d8bd5bead581c9401d22d0c03af/docs/v13/CLAIM_MATRIX.md)
- [docs/v13/REPRODUCE.md](https://github.com/ReviveCoding/pht-abc-physics-informed-extensions/blob/5d34947ad9445d8bd5bead581c9401d22d0c03af/docs/v13/REPRODUCE.md)
- [selected_results/v13/summary.json](https://github.com/ReviveCoding/pht-abc-physics-informed-extensions/blob/5d34947ad9445d8bd5bead581c9401d22d0c03af/selected_results/v13/summary.json)
