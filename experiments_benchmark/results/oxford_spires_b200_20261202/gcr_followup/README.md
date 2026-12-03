# GCR ablation on Christ Church 05

The pinned Row 5g GCR lowers pose error in some intermediate prefixes and increases error over this complete route. Pure Sim(3) stitching achieves the lowest measured error and inference time. A writeback guard protects that baseline on this route by declining every proposal. [Machine-readable results](results.json)

## Matched trajectory experiment

All four runs use the same 3,961 ordered RGB frames at a logical resolution of 512 × 384, the same weights, and the released Oxford Spires pose scorer. Each run used one NVIDIA B200. ATE uses one whole-trajectory Sim(3) alignment per method. Long-gap RPE uses matched endpoints separated by the stated number of original frames. Times are inference wall-clock seconds, with model loading, RGB staging, and metric scoring tracked separately.

| Row 5g variant | GCR calls / applied | ATE ↓ (m) | RPE-400 ↓ (m / °) | RPE-800 ↓ (m / °) | Inference ↓ (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pure Sim(3) stitching | 0 / 0 | 5.83 | 2.47 / 3.78 | 4.00 / 5.44 | 683.00 |
| Original GCR | 41 / 41 | 38.97 | 39.71 / 71.42 | 59.65 / 75.99 | 1284.16 |
| Timer-only GCR | 12 / 12 | 37.94 | 47.34 / 97.57 | 62.30 / 101.32 | 856.66 |
| Timer-only + held-out writeback guard | 12 / 0 | 5.83 | 2.47 / 3.78 | 4.00 / 5.44 | 807.66 |

The original rerun used 39 appearance-triggered and two timer-triggered calls. On their respective committed prefixes, 23 calls lowered ATE and 18 raised it. The separate terminal pass was skipped because the last window had already applied GCR. The original rerun reproduces the archived 38.97 m ATE from the [method comparison](../README.md#full-trajectory-3961-frames). Runtime in this table comes from the instrumented ablation.

The timer-only pair used the same 12 in-stream attempts, at zero-based chunks 2, 10, …, 90, without a duplicate terminal attempt. Timer-only GCR cut inference time by 33.3% relative to original GCR, while both long-gap translation RPE values increased. At the 1,540-frame prefix, a single timer-triggered update increased ATE from 6.19 m to 32.56 m.

The guard compares bidirectional reprojection on the same held-out static RGB matches before any geometry writeback. It rejected nine proposals that degraded those matches and three with insufficient support. The guard evaluation itself took 0.72 s across the route. Total GCR call time was 114.25 s, including candidate generation. The resulting full-route pose accuracy matched pure stitching to the displayed precision, with 124.66 s of added inference.

Offline interpolation of the recorded 1,540-frame proposal at a 0.25 update fraction still increased prefix ATE from 6.19 m to 9.29 m. This diagnostic changes the recorded poses for scoring without feeding them into subsequent stitching. [Per-call scores and interpolation results](results.json)

## Earlier archived Row 5 / Row 5b ablations

Row 5b enables an earlier GCR implementation on the Row 5 base configuration. The paired archive entries have matching sequence IDs and frame counts. These older runs lack the input, model, and environment fingerprints used in the Oxford experiment and use a different GCR implementation.

| Archived split | Sequences | Row 5 ATE ↓ (m) | Row 5b ATE ↓ (m) | Sequences with lower ATE |
| --- | ---: | ---: | ---: | ---: |
| [Bonn test](../../ablation_bonn_test_table.md) | 8 | 0.1660 | 0.1578 | 4 |
| [TUM Dynamics test](../../ablation_tum_dynamics_test_table.md) | 4 | 0.0600 | 0.0807 | 0 |
| [PointOdyssey sample](../../ablation_pointodyssey_sample_table.md) | 2 × 256 frames | 0.0672 | 0.0797 | 0 |

The Bonn mean improvement was driven by `rgbd_bonn_person_tracking`, where ATE changed from 0.2799 m to 0.1897 m. This records a scene-level gain for the earlier implementation.

## Conclusion

The results support keeping GCR as an experimental correction module. A long-sequence accuracy claim requires held-out evidence that applied corrections lower both full-route ATE and long-gap RPE relative to the GCR-off control. Christ Church 05 provides a regression case for preserving accurate stitching. The present Oxford follow-up evaluates poses on one route.
