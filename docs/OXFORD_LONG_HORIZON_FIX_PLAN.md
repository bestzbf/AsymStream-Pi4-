# Oxford Spires 超长程退化根因审计、Row 5i 架构升级与 B200 验证计划

> 生成日期：2026-12-03 · 对应基准：`experiments_benchmark/results/oxford_spires_b200_20261202/`（`christ-church-05`, 3,961 帧全轨迹 + 384 帧 stride-10 稠密重建）

---

## 一、问题定性与核心矛盾

在 B200 刚完成的超长户外校园基准 **`Oxford Spires (christ-church-05)`** 上，原版 `Row 5g`（`280bfa6`）暴露出严峻的长程全局精度与推理速度退化：

| 指标（`christ-church-05`, 3,961 帧） | **Row 5g（旧版）** | `LingBot-Map 2.0 causal` | `Stable3R-bounded` | `π⁴ joint` |
| --- | ---: | ---: | ---: | ---: |
| 局部相邻帧 `RPE-t` / `RPE-r` ↓ | **0.237 m / 1.83°** | 0.601 m / 4.34° | — | OOM |
| 全局 `ATE` ↓ | 38.97 m | **15.12 m** | 37.86 m | OOM (177.6 GiB) |
| 全局 `AUC@5` / `AUC@30` ↑ | 1.48% / 8.19% | **5.73% / 21.70%** | 0.34% / 4.21% | OOM |
| 稠密重建 `CD` ↓ / `F1@4m` ↑ (384 帧) | 2.28 m / 82.14% | **1.76 m / 86.29%** | — | — |
| 峰值显存 ↓ | **7.59 GiB** | 12.28 GiB | 18.44 GiB | 177.59 GiB |
| 总推理耗时 ↓ | 1,341 s（22.4 min） | **186 s（3.1 min）** | 802 s | OOM |

**最关键的科学线索**：`Row 5g` 的**局部帧间精度比 `LingBot-Map 2.0` 强 `2.5×`**，显存低 `38%`，但全局 `ATE` 反落后 `2.6×` 且耗时慢 `7.2×`。这说明病根并非冻结 $\pi^4$ 几何能力不足，而是**扁平 60 帧 GCR 与开环拼接在 $T > 1,000$ 帧大尺度户外场景上的结构性上限**。

---

## 二、RTX 5090 硬件级实测分析（推翻盲猜，锁定真凶）

我们在 `weidian-5090`（NVIDIA RTX 5090, PyTorch `2.10.0+cu128`, `sm_120`）上完成了 3 项精确剖析实验：

### 1. SDPA Head-Dim 实测（精确匹配 64 帧 `512×384`，`N = 49,472`, `BF16`）
| Head Dim `D` | 单层平均耗时 | 18 层全局注意力合计 | 可用后端 | 结论 |
| ---: | ---: | ---: | --- | --- |
| `D = 64`（原生） | `182.2 ms` | `3.28 s` | `FLASH / CUDNN / EFFICIENT` | 最快 |
| `D = 72`（当前 rank-1 软偏置） | **`247.5 ms`** | **`4.45 s`** | `FLASH / CUDNN / EFFICIENT` | **未退出 FlashAttention**（仅 +36%，且快于 `D=128`） |
| `D = 128` | `320.4 ms` | `5.77 s` | `FLASH / CUDNN / EFFICIENT` | 更慢，不应盲目改成 128 |

### 2. 端到端模块拆解（108 帧 `rgbd_bonn_balloon`，3 chunks + 1 GCR）
* `run_geometry`（4 次）：占总耗时 **`80.8%`**（`80.96 s`，单次 `20.24 s`）
* `run_motion_decoder`（3 次）：仅 **`3.9%`**（`3.86 s`）
* `run_motion_mask_cached`（3 次）：仅 **`2.8%`**（`2.76 s`）
* `encode_frames_cached`（4 次）：仅 **`2.1%`**（`2.12 s`）
* `align_chunk`（2 次）：仅 **`0.6%`**（`0.57 s`）

> 结论：此前猜测“跳过 `MotionDecoder` 能省一半耗时”被实测推翻（它只占 `6.7%`）；真正的大头集中在 **`run_geometry`（80.8%）** 与 **GCR 后处理/memmap 读写**！

### 3. `run_geometry` 内部微剖析 —— 找到 `5.38×` 速度黑洞！
在 64 帧 `512×384` 上拆分 `run_geometry` 内部（总计 `27.63 s`）：
* `encode + 16-loop geometry_decoder`：仅 **`~2.15 s`（7.8%）**
* `camera_head + metric_head`：仅 **`0.26 s`（0.9%）**
* **`point_head + depth_refiner`（原版 `split(1)` 逐帧串行 FP32 循环）**：高达 **`25.22 s`（独占 `91.3%`！）**

| `point_head_batch_size` | `point_head + depth_refiner`（64 帧） | 相对 `split(1)` 提速 | 峰值显存 |
| ---: | ---: | ---: | ---: |
| `split(1)`（旧版 `Row 5g`） | `25.22 s` | `1.00×` | `3.20 GiB` |
| `split(4)` | `6.92 s` | `3.64×` | `3.94 GiB` |
| **`split(8)`（新版 `Row 5i`）** | **`4.69 s`** | **`5.38×`** | **`4.79 GiB`** |
| `split(16)` | `7.18 s` | `3.51×` | `6.50 GiB` |

> **单单将 `point_head_batch_size` 从 `1` 改为 `8`**，就将单次 64 帧 `run_geometry` 从 `27.63 s` 压降至 **`~7.1 s`（端到端提速 ~3.9×）**，峰值显存仅增至 `4.79 GiB`！预计 B200 上 3,961 帧 Oxford 耗时将从 **`1,341 s` 降至 `~250–350 s`**。

---

## 三、精度塌方的 4 个结构根因与 `Row 5i` 架构升级

1. **扁平 60 帧 GCR 被拉断共视（Zero Co-visibility）**：
   * 3,961 帧（及 stride-10 的 384 帧稠密流）上，60 个 GCR 关键帧平均间隔 `64–66` 原始帧，相邻关键帧几乎零视觉重叠；原验证器在 `n_old < 32` 时直接放行盲猜位姿（`streaming_pipeline.py:L743`），12 次全局 GCR 反复把原本 `0.237 m` 的高质量流式里程计越修越歪。
   * **Row 5i 改进**：引入 **共视保持的子图局部 GCR（`gcr.max_submap_span_frames: 1080`）+ DINO 原型低共视硬拦截（`gcr.reject_low_covis_pairs: true`，无共视且 `dino_cos < 0.72` 直接拒绝，兼治 3,961 帧全流与 384 帧 stride-10 稠密流）**。短/中视频（≤ 1,080 帧，覆盖全套 `Sintel / Bonn / TUM Dynamics`）保持单子图零拆分；超长视频始终在密共视（间距 ≤ 18 帧）子图内精修，子图首帧锚定保证 $C^0$ 连续。
2. **静态锚 `k_static = 4` 污染户外窗口且让回环全盲**：
   * 旧版每块都强行注入 4 个几百米外的远景静态锚，既污染 `V_k` 注意力与 `metric_scale`，又使回环检测仅限于 4 帧。
   * **Row 5i 改进**：
     * **共视门控静态锚注入（`window.covis_gated_static_anchors: true`）**：仅在余弦相似度 ≥ `0.65` 或视锥覆盖 ≥ `0.15` 时才注入静态锚；否则释放槽位扩大为 `chunk_new: 48, overlap: 12`（少 10% chunk + 多 50% 重叠）；
     * **全历史轻量 DINOv3 地点库（`AnchorManager.record_chunk_place / retrieve_loop_chunks`）**：每块永久存档 3 个 1D 归一化原型（3,961 帧仅 ~0.5 MB CPU，0 B GPU 显存），用序列一致 Triplet 检索找回任意历史重访路段。
3. **纯开环串联 + 户外 `1/(d^2+1)` 逆深度权重失衡**：
   * **Row 5i 改进**：
     * **尺度归一化逆深度权重（`sim3.scale_normalized_inv_depth: true`）**：改为 `1 / ((d / d_med)^2 + 1)`，在室内（`d_med ≈ 2 m`）与原版等价，在户外（`d_med ≈ 15 m`）不再被脚下路面淹没建筑立面约束；
     * **冻结 $\pi^4$ 联合回环子窗验证 + 平滑 $\operatorname{Sim}(3)$ PGO（`sim3.enable_loop_subwindow_pgo: true`）**：检索到跨子图候选回环（`loop_subwindow_min_chunk_gap: 12`, `cooldown: 3` chunks，避免子图内部冗余重复触发）后，各取 16 帧（合计 `32 ≤ 64` 帧，高共视、$O(1)$ 显存）做一次冻结 $\pi^4$ 前向，用精确李群公式 $\Delta T_{\text{src}\to\text{dst}}^{\text{loop}} = T_{\text{src}}^{-1} (S_a S_b^{-1} T_{\text{dst}})$ 计算带残差/尺度双门控验收的回环边，交由 `Sim3PoseGraphOptimizer` 全局求解并以 `warp_trajectory_to_keyframe_poses` 平滑形变（零块间跳变）。
4. **GCR 全历史 memmap 重复读写（>100 GiB I/O）**：
   * **Row 5i 改进**：开启 **懒尺度数组（`gcr.lazy_local_point_scaling: true`）**，用 1D `frame_scales[T]`（16 KB）替代每次 GCR 逐帧重写 `9.3 GiB` `global_local_pts`，仅在最终导出前应用一次。

配置文件：
* 完整版：`configs/ablations/row5i_long_horizon_loop_pgo.yaml`（基准适配器名 `asymstream-row5i`）
* 拆解对照版（仅 Submap GCR + 加速，关闭 Loop PGO）：`configs/ablations/row5i_submap_gcr_only.yaml`

---

## 四、RTX 5090 实测验证与参数定型

1. **端到端实测提速与调参依据（`TUM Dynamics / walking_halfsphere`, `T = 1,065` 帧）**：
   * 即使在 GPU 1 与 3 个活跃 PStudio 进程共卡条件下，`Row 5i`（首版 `submap=600, gap=6`）速度仍从 `row5g_mkgauge` 的 `0.53 fps` 飙升至 **`1.35 fps`（实测端到端 `2.55×` 提速）**，`rpe_trans = 0.00766 m`、`abs_rel = 0.0672` 均优于对照（`0.0077 m / 0.0677`），峰值显存仅 `5.70 GiB`。
   * 同时发现 `submap=600` 将 1,065 帧单室序列一分为二使 `ATE` 略增 `+3.3 mm`（`0.0196 → 0.0229 m`），且 `gap=6` 无冷却时间导致单室内触发了冗余回环子窗；据此定型为 **`max_submap_span_frames=1080` + DINO 原型低共视拦截 (`<0.72`) + `loop_subwindow_min_chunk_gap=12 / cooldown=3`**，兼顾 ≤1,080 帧室内零拆分与 3,961 帧户外跨子图精准闭环。
2. **全量回归排队中（自动同步 GitHub）**：
   * 最终定型版 `Row 5i` 已在 `weidian-5090` 挂接自动接力队列：待 GPU 1 正在收尾的 `row5g_target_surface:tapvid3d_pstudio_minival`（约 15–20 分钟）释放显存后，将自动满速跑完 `Sintel (21)`、`TUM Dynamics (4)`、`Bonn (8)` 与 `PointOdyssey (13)`，并通过 16T NAS 由 `zbf-3090` 守护进程自动同步至 `MULTI_SERVER_SCHEDULE.md`。

---

## 五、B200 验证执行清单（按优先级 P0 → P1 → P2）

`experiments_benchmark/results/oxford_spires_b200_20261202/run_oxford.py` 已无损新增 `--method row5i` 与可选 `--asym-config` 参数（不改动已有 `row5g` 冻结行为），请在 B200 拉取最新 `origin/main` 后按以下三步顺序验收：

### Stage A（最快诊断，仅 ~1 分钟）：`christ-church-05` Dense 384 帧消融对比
用完全相同的冻结 dense plan，直接对比 **旧版 `Row 5g` (`CD 2.28 m / ATE 23.51 m / 128.4 s`)** 与 **`Row 5i-submap-only`** 及 **`Row 5i-full`**：
```bash
git pull --ff-only origin main

# A1. 仅子图共视 GCR + 尺度归一化逆深度 + split(8)（隔离“拉断共视 GCR”倒灌误差）
python experiments_benchmark/results/oxford_spires_b200_20261202/run_oxford.py \
  --assets "$ASSETS" --lingbot-source "$LINGBOT_V2" --asym-source "$PWD" \
  --plan "$DENSE_PLAN" --method row5i \
  --asym-config configs/ablations/row5i_submap_gcr_only.yaml \
  --scene christ-church-05 --output "$RESULT_ROOT/dense/row5i_submap_only/christ-church-05"

# A2. 完整 Row 5i（Submap GCR + 冻结 π⁴ 联合回环子窗 Sim(3) PGO）
python experiments_benchmark/results/oxford_spires_b200_20261202/run_oxford.py \
  --assets "$ASSETS" --lingbot-source "$LINGBOT_V2" --asym-source "$PWD" \
  --plan "$DENSE_PLAN" --method row5i \
  --scene christ-church-05 --output "$RESULT_ROOT/dense/row5i/christ-church-05"
```

### Stage B（核心硬刚，约 ~4–6 分钟）：`christ-church-05` 全长 3,961 帧轨迹验证
```bash
# B1. Row 5i-submap-only 全轨迹对照（量化去掉零共视全局 GCR 后的净收益）
python experiments_benchmark/results/oxford_spires_b200_20261202/run_oxford.py \
  --assets "$ASSETS" --lingbot-source "$LINGBOT_V2" --asym-source "$PWD" \
  --plan "$POSE_PLAN" --method row5i \
  --asym-config configs/ablations/row5i_submap_gcr_only.yaml \
  --scene christ-church-05 --output "$RESULT_ROOT/pose/row5i_submap_only/christ-church-05"

# B2. 完整 Row 5i 全轨迹验证（目标：ATE 从 38.97m 压进 <15m，耗时从 1,341s 压进 <350s，显存 <8 GiB）
python experiments_benchmark/results/oxford_spires_b200_20261202/run_oxford.py \
  --assets "$ASSETS" --lingbot-source "$LINGBOT_V2" --asym-source "$PWD" \
  --plan "$POSE_PLAN" --method row5i \
  --scene christ-church-05 --output "$RESULT_ROOT/pose/row5i/christ-church-05"
```

### Stage C（验收达标后放开）：`TUM Long` 回归 + Oxford 其余路线
1. **`TUM Long (2/2)` 回归**：确认 `Row 5i` 保住 `Row 5g` 的 `0.0144 m` SOTA 且速度提速 ~3–4×：
   ```bash
   python experiments_benchmark/run_full_benchmark.py --method asymstream-row5i \
     --manifest "$ASSETS/manifests/tum_long.json" --data-root "$DATA" \
     --asset-root "$ASSETS" --output "$OUTPUT/row5i/tum_long"
   ```
2. **Oxford Spires 放开其余路线**：若 Stage B 中 `Row 5i` 在 `christ-church-05` 上达到 **`ATE ≤ 16 m` 且 `final_inference_seconds ≤ 400 s`**，即可恢复 Oxford 其余代表性路线，形成论文中最具说服力的 **4,000 帧超长程 $O(1)$ 显存闭环消融主表**（`Flat GCR (Row 5g)` → `Co-vis Submap GCR (Row 5i-submap)` → `Submap GCR + π⁴ Loop-Subwindow PGO (Row 5i)`）。
