# Oxford Spires on one NVIDIA B200

We compare AsymStream-Pi4 Row 5g, the released LingBot-Map 2.0 causal checkpoint, Stable3R with FERM, and joint π⁴. Each of the four methods consumes the same rectified monocular cam0 RGB frames in the same order. The logical input is 512 × 384. Stable3R pads the right and bottom to its patch grid, then crops its local point predictions to the common logical input. The archive contains metrics, run metadata and input fingerprints. The source images, GT files, and checkpoints stay with their respective providers.

## Protocol

| Track | Routes | RGB input | Metrics |
| --- | ---: | --- | --- |
| Trajectory | 10 | All 74,834 frames. 74,213 have valid associated poses. | Sequence-mean Sim(3) ATE and official micro AUC, with RPE and per-route values in JSON |
| Dense | 10 | 3,839 selected frames from the 38,380-frame metric source, starting at index zero with stride 10 | Official CD and F1@4m, plus accuracy and completeness |

The scorer and LingBot driver are pinned to the released benchmark at [6d38be3](https://github.com/Robbyant/lingbot-map-v2/tree/6d38be3d17a5ed926d6e1f9edc2eb23e9e7d94cf). Its full-timeline setting uses the public Uniform320 persistence policy. The Table 2 configuration in the paper used a different keyframe budget. Rows without GT stay in the full input and are masked during scoring. The methods receive RGB, plus their own predictions for geometry. [Released benchmark instructions](https://github.com/Robbyant/lingbot-map-v2/blob/6d38be3d17a5ed926d6e1f9edc2eb23e9e7d94cf/benchmark/README.md) · [Paper protocol](https://arxiv.org/html/2611.36099v1#S5)

The dense references are **regenerated vendor TLS**. We run the pinned LingBot v1 camera association, CUDA point projection and visibility filter, then the released v2 reference builder with its prescribed grid, common ROI and scoring parameters. The raw view list, timing association, TLS asset, depth and reference hashes are recorded. The original paper's preprocessed depth bundle has no published fingerprint, so these are matched reruns using the released scoring protocol and frozen regenerated inputs. [Oxford source data](https://huggingface.co/datasets/ori-drs/oxford_spires_dataset/tree/6dd5b6ec224e098b1dc1a795668392fc3d3e8d81) · [LingBot v1 camera preparation](https://github.com/Robbyant/lingbot-map/blob/0d9b790b395b7aa09860e9b4c08d8b46cf7620fe/preprocess/oxford.py)

## Methods and timing

- Row 5g is pinned to [280bfa6](https://github.com/bestzbf/AsymStream-Pi4-/tree/280bfa6f6d387482ea9559b0111108c2d30c1f81). Its latency distinguishes the first committed chunk from the final GCR-corrected batch. Full RGB and large host output arrays use file-backed storage.
- LingBot-Map 2.0 uses the released pure causal checkpoint and official persistence policy. First output includes the eight-frame initialization.
- Stable3R-bounded uses official FERM with 16 middle frames, four sparse anchors, an anchor gap of 50 and BF16. The pinned release uses the reference backend with FERM. Selected outputs are streamed to a file-backed CPU sink. [Stable3R release](https://arxiv.org/html/2611.41722v1#A3.SS3)
- Joint π⁴ processes the complete official track input together. A confirmed single-card CUDA OOM is recorded without a score. No shortened reruns enter this row.

Each formal case runs in its own process with exclusive B200 access. The result records PyTorch peak allocated and reserved VRAM, sampled device memory, host RSS, first model output and final inference time. Decode and file staging, startup, and final output hashing are tracked by the wider prediction wall-clock measurement. CPU metric evaluation is recorded separately. Short diagnostic prefixes are kept outside the formal tables.

## Christ Church 05

The ten-route run was paused after the first matched comparison. This table contains per-route results. The data and plans for additional routes are retained.

### Full trajectory, 3,961 frames

| Method | ATE ↓ (m) | AUC@5 ↑ (%) | AUC@30 ↑ (%) | Device peak ↓ (GiB) | First output ↓ (s) | Final inference ↓ (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Row 5g | 38.97 | 1.48 | 8.19 | 7.59 | 29.41 | 1341.19 |
| LingBot-Map 2.0 causal | 15.12 | 5.73 | 21.70 | 12.28 | 15.12 | 185.97 |
| Stable3R-bounded | 37.86 | 0.34 | 4.21 | 18.44 | 2.89 | 802.46 |
| π⁴ joint | cuda_oom | — | — | 177.59 | — | — |

### Dense reconstruction, 384 metric frames

| Method | CD ↓ (m) | F1@4m ↑ (%) | Accuracy ↓ (m) | Completeness ↓ (m) | Device peak ↓ (GiB) | Final inference ↓ (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Row 5g | 2.28 | 82.14 | 3.08 | 1.48 | 7.45 | 128.35 |
| LingBot-Map 2.0 causal | 1.76 | 86.29 | 2.44 | 1.08 | 12.27 | 30.68 |

### Pose diagnostic

On the full trajectory, Row 5g has lower consecutive-frame RPE but higher global ATE and lower all-pair AUC than LingBot-Map 2.0. In the separate dense input stream, the translation RPE at gaps of 16 and 128 selected frames is 15.94 / 55.25 m for Row 5g and 11.12 / 24.21 m for LingBot-Map 2.0. This is a one-route diagnostic using the official stream's sampled views and a fixed per-method whole-sequence Sim(3). It supports investigating long-range consistency. [Diagnostic by frame gap](dense_pose_gap_diagnostic.json)


### GCR follow-up

On the same 3,961-frame pose input, pure Sim(3) stitching achieved 5.83 m ATE, compared with 38.97 m for original GCR and 37.94 m for timer-only GCR. The writeback guard returned pose accuracy to the pure-stitching level by declining all 12 updates. The follow-up includes matched long-gap RPE, inference times, and earlier Row 5b archive comparisons. [GCR ablation and scope of the conclusion](gcr_followup/README.md)

## Reproduction

Prepare the data with the files in this directory. The release checkpoint, official LingBot Map2 checkout, v1 Oxford preparation and visibility sources, and each model checkout belong in separate directories. The benchmark uses a Python 3.10 CUDA environment with PyTorch, NumPy, SciPy, OpenCV, FlashInfer, and Open3D. Bodleian E57 additionally requires pye57. Use the native model weights documented in the project benchmark asset manifest.

For each scene, run the native Oxford adapter and upstream planner via the pinned LingBot Map2 release. Point the upstream data YAML to the prepared full or metric tree and the corresponding dense reference directory. Run the common adapter on the resulting immutable plan.

```bash
python run_oxford.py --assets "$ASSETS" --lingbot-source "$LINGBOT_V2" \
  --asym-source "$ROW5G_SOURCE" --plan "$PLAN" --method row5g \
  --scene christ-church-05 --output "$RESULT_ROOT/row5g/christ-church-05"
python collect_oxford.py --lingbot-source "$LINGBOT_V2" --plan "$PLAN" \
  --receipts "$RESULT_ROOT"
```
