# Row 5i-v2 on Oxford Spires Christ Church‑05

The B200 reruns used AsymStream-Pi4 revision `62eadd517a26965098c380413d63806ff9dbb386`, the released Oxford full-timeline pose plan, and the same 3,961 RGB frames, π⁴ weights, and ground truth as the archived stitch-only control. ATE uses the official trajectory-level Sim(3) alignment. RPE@800 uses 3,161 pairs at a gap of 800 raw frames. Inference timing starts after model loading and RGB staging.

| Configuration | ATE (m) ↓ | Translation RPE@800 (m) ↓ | Rotation RPE@800 (°) ↓ | Inference (s) ↓ |
| --- | ---: | ---: | ---: | ---: |
| Archived stitch-only | 5.333 | 3.220 | 5.736 | 595.13 |
| v1 PGO only | 5.333 | 3.209 | 5.735 | 706.81 |
| v1 GCR + PGO | 7.573 | 19.120 | 27.049 | 1,009.40 |
| v2 PGO only | 37.110 | 46.163 | 70.643 | 731.93 |
| v2 GCR + PGO | 31.954 | 43.908 | 78.810 | 1,032.02 |

The terminal PGO solve increased ATE from 6.111 to 37.110 m in the PGO-only run and from 24.252 to 31.954 m in the full run. Translation RPE@800 rose from 3.493 to 46.163 m and from 31.139 to 43.908 m, respectively. The graph objective decreased in both runs. The separate pre-PGO scores measure the effect of the terminal solve on the same trajectory.

The PGO-only run accepted 20 of 30 loop candidates. The full run accepted 18 of 32. All 36 GCR calls in the full run wrote back updates. The global co-visibility rejection counter and local RPE rejection counter both stayed at zero. The full-run trajectory was already worse when it reached the solver. This two-run panel isolates the terminal PGO effect and leaves the independent effect of the v2 GCR changes unmeasured.

The receipts include the effective `pipeline_diag`, official scores, long-gap diagnostics, model and plan fingerprints, and the prediction hashes.

- [v2 PGO-only receipt](row5i_v2_loop_pgo_only_pose.json)
- [v2 GCR + PGO receipt](row5i_v2_full_pose.json)
