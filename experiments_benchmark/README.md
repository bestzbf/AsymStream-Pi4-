# AsymStream-Pi4 — Multi-Server Evaluation & High-VRAM Benchmark Kit

This directory packages everything required to:
1. Reproduce **all high-VRAM upper bounds of the original $\pi^4$ (`yyfz/Pi4`)** (`Row 0` full-joint on 80GB/141GB GPUs, `Row 1` 240-frame stride upper bound, `Row 2` large-window chunking `W=128/256`).
2. Evaluate **external SOTA baselines** (e.g., `LingBot-Map 2.0`, `InfiniteVGGT`, `StreamVGGT`, `CUT3R`, `MonST3R`, `PAGE-4D`, `TAPIP3D`, `SpatialTrackerV2`, `CoTracker3`) under the **exact same dataset loaders and metric protocols** via [`eval_external_predictions.py`](eval_external_predictions.py).
3. Compare and automatically merge results from your **RTX 3090 (24 GB)** runs ([`results/`](results/)) with new **high-VRAM A100/H100/H200** and **external baseline** runs via [`merge_multi_server_tables.py`](merge_multi_server_tables.py).

---

## Directory Layout

* `configs_high_vram/` — Ready-to-run YAML configs for $\ge 80\text{ GB}$ GPUs (`row0_full_joint_highvram`, `row1_stride_240f_highvram`, `row2_naive_chunk_w128`, `row2_naive_chunk_w256`, `row5_asymstream_w128_highvram`).
* `results/` — Snapshotted RTX 3090 (24 GB) evaluation tables & per-dataset JSONs (`PointOdyssey test` 13 seqs / 29,499 frames, `TUM RGB-D Dynamics` 4 seqs, `Bonn RGB-D Dynamic` 8 seqs, `PointOdyssey sample`).
* `setup_eval_server.sh` — Bootstraps `third_party/Pi4`, installs editable packages, and downloads `checkpoints/pi4/model.safetensors` (~2.0 GB).
* `download_eval_datasets_only.sh` — Downloads **only** the finalized 8 evaluation benchmarks (~64.5 GB full suite: `TUM Dynamics`, `TUM Long`, `Bonn`, `Sintel`, `PointOdyssey test/sample`, `TAPVid-3D PStudio + ADT + DriveTrack`; pass `--core-only` for ~44 GB without ADT/DriveTrack). Skips the 134 GB `PointOdyssey train` split.
* `run_high_vram_pi4_baselines.sh` — One-command launcher for all high-VRAM original $\pi^4$ configs + automatic table merging.
* `eval_external_predictions.py` — Standalone metric evaluator for any external method's exported `.npz` predictions.
* `merge_multi_server_tables.py` — Merges multi-server result directories into unified Markdown / LaTeX / JSON tables.
* `RESULTS_SUMMARY.md` — Verified RTX 3090 baseline & ablation results snapshot.
* `EXTERNAL_BASELINES.md` — External SOTA baseline list, capability matrix, and exact `.npz` export guide.
* `B200_EXTERNAL_PLAN.md` — Prioritized B200 single-GPU queue (`P0`/`P1`/`P2` + [`run_b200_external_queue.sh`](run_b200_external_queue.sh)) for `TUM/Bonn/TUM-Long`, `PointOdyssey test`, and remaining `TAPVid-3D` external baselines.
* `DATASETS_AND_PROTOCOLS.md` — Dataset specifications, exact metrics, and alignment rules.

---

## Quickstart on a High-VRAM Server (A100 80GB / H100 / H200)

```bash
# 1. Clone and activate your PyTorch >= 2.4 CUDA environment
git clone git@github.com:bestzbf/AsymStream-Pi4-.git
cd AsymStream-Pi4-
pip install pyyaml tqdm h5py tabulate safetensors opencv-python scipy timm

# 2. Clone upstream yyfz/Pi4 + install editable packages + download Pi4 weights
#    Add --official-hf if running outside mainland China
bash experiments_benchmark/setup_eval_server.sh

# 3. Download finalized evaluation benchmarks (~64.5 GB total; add --core-only to skip ~20.4 GB ADT/DriveTrack)
bash experiments_benchmark/download_eval_datasets_only.sh

# 4. Run high-VRAM original Pi4 upper bounds & large-window baselines + merge tables
bash experiments_benchmark/run_high_vram_pi4_baselines.sh
```

---

## Evaluating External SOTA Baselines (e.g., LingBot-Map 2.0 / CUT3R / TAPIP3D)

Export each sequence's prediction to `<pred_dir>/<seq_name>.npz` (see [`EXTERNAL_BASELINES.md`](EXTERNAL_BASELINES.md) for the exact tensor format), then run:

```bash
python experiments_benchmark/eval_external_predictions.py \
  --method lingbot_map2 \
  --dataset tum_dynamics \
  --pred-dir /path/to/lingbot_preds/tum_dynamics \
  --output-dir outputs_external

python experiments_benchmark/merge_multi_server_tables.py
```

Unified Markdown, LaTeX (`.tex`), and JSON comparison tables are written to `experiments_benchmark/merged_tables/`.
