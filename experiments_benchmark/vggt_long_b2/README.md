# VGGT-Long B2 adapter

This adapter runs the released VGGT-Long pipeline with frozen VGGT-1B, SALAD retrieval, and its final global Sim(3) optimization. Use the pose and depth results as an offline baseline. The PointOdyssey results cover pose and depth. [Official code at the pinned revision](https://github.com/DengKaiCQ/VGGT-Long/tree/52711e462568f7d6410bf21400977869d6629226) · [Paper](https://arxiv.org/html/2507.16443v1#S4.SS2)

## B200 assets and isolated dependencies

```bash
WORKSPACE=/workspace/AsymStream-Pi4
ASSETS="$WORKSPACE/benchmark_assets"
OXFORD="$WORKSPACE/outputs_external/oxford_spires_20261202"
PY=/data/miniconda3/envs/d4rt/bin/python
SIDE="$OXFORD/toolchain/vggt-long-site"

# Use an exact local checkout of the public upstream repository.
git clone https://github.com/DengKaiCQ/VGGT-Long.git "$ASSETS/sources/vggt-long"
git -C "$ASSETS/sources/vggt-long" checkout --detach 52711e462568f7d6410bf21400977869d6629226

# Prepare only the missing dependencies without modifying the torch/cu128 environment.
"$PY" -m pip install --target "$SIDE" --no-deps \
  'faiss-cpu==1.11.0' 'pytorch-metric-learning==2.8.1' 'pypose==0.7.3' \
  'numba==0.61.2' 'llvmlite==0.44.0'
export PYTHONPATH="$SIDE:$OXFORD/toolchain/extra-site${PYTHONPATH:+:$PYTHONPATH}"
```

The benchmark asset directory `weights/vggt-long` holds these three files. The adapter checks the published VGGT-1B LFS digest and records all weight digests.

| Local file | Official source |
| --- | --- |
| `model.pt` | [facebook/VGGT-1B model from pinned revision](https://huggingface.co/facebook/VGGT-1B/resolve/860abec7937da0a4c03c41d3c269c366e82abdf9/model.pt) |
| `dino_salad.ckpt` | [SALAD v1.0.0](https://github.com/serizba/salad/releases/download/v1.0.0/dino_salad.ckpt) |
| `dinov2_vitb14_pretrain.pth` | [DINOv2 ViT-B/14](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth) |

The official package uses the CPU FAISS flat index for descriptor lookup. This adapter selects the official Python Sim(3) solver and retains the intermediate arrays until scoring exports are written. Keep the installed Blackwell-compatible Torch 2.11 with cu128. [Upstream weights script](https://github.com/DengKaiCQ/VGGT-Long/blob/52711e462568f7d6410bf21400977869d6629226/scripts/download_weights.sh) · [License](https://github.com/DengKaiCQ/VGGT-Long/blob/main/LICENSE.txt) · [NVIDIA architecture matrix](https://docs.nvidia.com/datacenter/tesla/drivers/latest/cuda-toolkit-driver-and-architecture-matrix.html)

## Score the frozen sets

Set `ASYM_SOURCE` to the pinned AsymStream benchmark checkout and `ADAPTER` to the deployed `run_vggt_long_b2.py`. The outer B200 queue reserves the GPU before calling these commands. Inputs are verified against the current B200 frozen manifest/plan digests.

```bash
OUT="$WORKSPACE/outputs_external/vggt_long_b2"
for dataset in tum_long bonn tum_dynamics pointodyssey_test; do
  "$PY" "$ADAPTER" matched \
    --asym-source "$ASYM_SOURCE" --assets "$ASSETS" --data-root "$WORKSPACE/data" \
    --plan "$ASSETS/manifests/$dataset.json" --output "$OUT/$dataset"
done

for kind in pose dense; do
  "$PY" "$ADAPTER" oxford \
    --asym-source "$ASYM_SOURCE" --assets "$ASSETS" --lingbot-source "$OXFORD/lingbot-official" \
    --plan "$OXFORD/plans/routes/$kind/christ-church-05/plan/plan.json" \
    --output "$OUT/oxford_christ-church-05_$kind"
done
```

The adapter preserves evaluator-prepared RGB when staging PNGs, then invokes the published VGGT resize. The authoritative C2W stream comes from `camera_poses.txt`. Its overlap owner is the latest chunk covering a frame, so exported optical-axis depth uses that chunk's cumulative scale and camera calibration. Depth is resized as float32. For Oxford, the depth and intrinsics map back to the 512×384 crop before the official TLS scorer.

The released 60-frame/30-overlap setting is fixed. The paper reports 24 GiB RTX 4090 experiments, including Waymo near the capacity limit with 60-frame chunks. Record the actual peak at the matched image size before categorizing the task by VRAM. The official global retrieval and final refinement determine the latency scope. Intermediate storage lives under the output disk and is removed by the adapter after each scene.

## Validation

Five CPU fixtures cover exact RGB staging, C2W direction, the float32 Oxford depth/K map, overlap ownership with nonidentity per-chunk scales, and uncovered pixels after crop. All four manifest hashes and both Oxford plan hashes have also been checked on the B200 host in CPU-only mode. The upstream Python Sim(3) path was exercised on a synthetic loop constraint and returned finite poses with a lower solver objective. Real model inference remains to be validated in the scheduled GPU run.

```bash
CUDA_VISIBLE_DEVICES='' python -m pytest -q test_vggt_long_b2.py
```
