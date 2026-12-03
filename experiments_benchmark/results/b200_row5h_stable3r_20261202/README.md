# B200 geometry benchmarks for Row 5h and Stable3R

Each sequence uses its frozen RGB frames and GT. We use full-sequence Sim(3) pose alignment and one depth scale per sequence. Each sequence contributes equally to the reported mean. ATE is in metres. AbsRel is dimensionless.

## Row 5h paired with Row 5g

| Dataset | Scenes | Row 5g ATE ↓ | Row 5h ATE ↓ | Δ ATE | Row 5g AbsRel ↓ | Row 5h AbsRel ↓ | Δ AbsRel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bonn | 8/8 | 0.038577 | 0.040016 | +0.001439 | 0.034233 | 0.034281 | +0.000048 |
| tum_long | 2/2 | 0.014392 | 0.014806 | +0.000413 | 0.030082 | 0.030392 | +0.000310 |

A negative paired difference means that Row 5h reduced the error. The TUM Long control reuses the archived Row 5g run. Bonn uses a B200 Row 5g control. The pairing checks sequence ID, frame count, image size and hashes of the inputs and GT.

## Stable3R

The reference backend runs in BF16. Full uses the complete history. Bounded retains 16 middle frames and 4 sparse frames with an anchor gap of 50. Both use the official checkpoint at the revision recorded in the JSON. The geometry metrics use camera-to-world poses and the z component of camera-local points. [Upstream source](https://github.com/venite-xjc/Stable3R) · [Official checkpoint](https://huggingface.co/venite/Stable3R)

| Dataset | Method | Scored / total | GPU OOM | ATE ↓ | AbsRel ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| bonn | stable3r-full | 4/8 | 4 | 0.052472 | 0.029344 |
| bonn | stable3r-bounded | 8/8 | 0 | 0.112533 | 0.032321 |
| tum_long | stable3r-full | 0/2 | 2 | — | — |
| tum_long | stable3r-bounded | 2/2 | 0 | 0.081573 | 0.043721 |
| sintel | stable3r-full | 21/21 | 0 | 0.076658 | 0.271797 |
| sintel | stable3r-bounded | 21/21 | 0 | 0.105095 | 0.273195 |
| tum_dynamics | stable3r-full | 0/4 | 4 | — | — |
| tum_dynamics | stable3r-bounded | 4/4 | 0 | 0.040848 | 0.066706 |
| pointodyssey_test | stable3r-full | 0/13 | 13 | — | — |
| pointodyssey_test | stable3r-bounded | 13/13 | 0 | 0.184888 | 0.077098 |

Tables include completed dataset–method groups. Means for groups with OOM use the scored sequences. [Per-sequence results and input fingerprints](results.json) · [Benchmark code](https://github.com/bestzbf/AsymStream-Pi4-/tree/970da4498722dede5b37f5087d6a0cfc42c5b9e0)

## Reproduction

From the pinned checkout, set DATA to the benchmark dataset directory and ASSETS to the directory holding the frozen manifests, sources and weights. Row 5h uses the base multi-keyframe GCR configuration. On B200 the long sequences use file-backed FP32 arrays for the output point maps and the sequence-wide depth median.

```bash
python experiments_benchmark/run_full_benchmark.py --method asymstream-row5h \
  --config configs/ablations/row5h_asymstream_pose_gcr_v2.yaml \
  --manifest "$ASSETS/manifests/tum_long.json" --data-root "$DATA" \
  --asset-root "$ASSETS" --output "$OUTPUT/row5h/tum_long"
python experiments_benchmark/run_full_benchmark.py --method stable3r-bounded \
  --manifest "$ASSETS/manifests/sintel.json" --data-root "$DATA" \
  --asset-root "$ASSETS" --output "$OUTPUT/stable3r-bounded/sintel"
```

Select `stable3r-full` for complete-history inference and give each method its own output directory. The official source is staged under `sources/stable3r` and the official model under `weights/stable3r`.
