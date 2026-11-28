# AsymStream-Pi4：2025–2026 顶会前沿架构调研与可组合创新库（SOTA Innovation Library）

> 本文档面向冻结 $\pi^4$（1.9 GB）底座上的 $O(1)$ 显存流式 4D 重建与千帧级 3D 任意点追踪架构 **AsymStream-Pi4**，系统梳理 2025–2026 年顶会 25+ 项前沿代表作的核心结构与数学思想，蒸馏出 **12 个可独立开关、可正交组合的模块化创新（`M1`–`M12`）**，明确每个模块在仓库中的落点文件、预期增益指标、风险点，并给出 **4 波次实验寻优路线图** 与 **已排雷的反面经验清单**。

---

## 一、诊断基准现状：为什么需要这些结构创新？

基于当前 RTX 3090 上已跑出的真实全量实验，我们能精准锁定系统的优势边界与剩余瓶颈：

1. **已验证的绝对优势（$O(1)$ 显存 + 追踪 + 动态深度全面领先）**：
   - **TUM RGB-D Dynamics 全量（741–1,065 帧）**：`row5_asymstream_tier1` 峰值显存仅 `5.10 GiB`（原版 `row0_full_joint` 4/4 OOM），`ate_rmse = 0.0600`（优于 `row3` `0.0654`、大幅优于 `row2` `0.1540`），`abs_rel = 0.0667`。
   - **Bonn RGB-D Dynamic（全长动态）**：`row5` `abs_rel = 0.1482`、`delta_125 = 0.8505`、`rpe_rot_deg = 1.0558`，均领先 `row2 / row3`。
   - **PointOdyssey test 全量 13 序列（1,149–4,325 帧，总 29,499 帧）**：`row5_asymstream_tier1` **13/13 零 OOM**（`max_peak_vram_gib = 4.58 GiB`，原版 $\pi^4$ 13/13 OOM），`abs_rel = 0.0637`（离线 `row1_stride` 为 `0.1404`）、`aj_3d = 0.5094`（`row1` 为 `0.4858`）、`mte_2d = 7.73 px`（`row1` 为 `12.25 px`）、长遮挡再现 **`aj_3d_reapp = 0.6891` / `oa_reapp = 89.99%`**。
2. **明确可见的四大提升空间**：
   - **瓶颈 1（千帧累积相机漂移与尺度游走）**：`PointOdyssey test` 上 `row5` `ate_rmse = 0.1495`（vs 离线 `row1_stride = 0.0388`），因为局部锚点在 50–99 个 chunk 上仍有逐步累加的 Sim(3) 漂移，且已写入 `global_world_pts` 的脏状态不会被后续回环重巩固修复。
   - **瓶颈 2（新到高动态帧的首轮几何无掩码盲区）**：`run_geometry` 对新到达的 `new_indices` 初次推理时还没有 Hiera `MotionMask`，高动态场景（如 `dancingroom`、`walking_rpy`）首轮几何注意力和位姿易被前景行人轻微拉偏。
   - **瓶颈 3（长序列吞吐速度与视角上下文覆盖受限）**：当前流式速度约 `2.4–3.1 fps`，且受 `w_max = 64` 限制、`M_stat` 仅能保留 4 帧完整帧。
   - **瓶颈 4（极端遮挡再现、大位移尺度耦合与外观剧变）**：Tier-1 每条追踪仅保留 Origin + 单张 Refresh 模板，人/物转身 180° 后单模板余弦匹配率下降；Tier-2 当前采用对角 `SelectiveDiagonalSSMBlock`（缺少精准键-值擦除算子 `I - β k k^T`），且特征未严格解耦相机系/世界系。

---

## 二、2025–2026 顶会全景调研矩阵（6 大技术谱系，25+ 代表作）

| 研究谱系 | 代表工作 | 会议 / 年份 | 核心思想摘要 |
| :--- | :--- | :--- | :--- |
| **1. 流式 3D/4D 几何与记忆压缩** | **LingBot-Map 1.0 / 2.0** | arXiv:2604 / ECCV 2026 BPC | GCT 三层记忆（Anchor + Pose-Ref + Compact Trajectory）+ 2.0 端到端 **GCR 双向重巩固重写缓存** |
| | **LoGeR** | 2026 | Chunk 内双向推理 + 跨 Chunk **混合记忆**（参数化 TTT 抑漂 + 非参数 SWA 滑窗精对齐） |
| | **FastVGGT / HTTM** | ICLR 2026 | 诊断全局注意力 **Token Collapse**；三分区（首帧/显著/空间均匀随机）Token Merging **提速 4×** |
| | **InfiniteVGGT** | Jan 2026 | 基于 Key-Space 多样性的免训练 **Rolling KV 剪枝**，实现 10,000 帧有界显存 |
| | **WinT3R** | Sep 2025 | 滑动重叠窗 + 极轻量全局 **Camera Token Pool** 提供长程相机几何约束（~17 FPS） |
| | **STream3R** | ICLR 2026 | Decoder-Only 因果 Transformer + KV-Cache 流式点图预测 |
| | **FrameVGGT / OVGGT** | 2025–2026 | 最远点 $k$-center 几何无退化锚点选帧（FrameVGGT）+ 重投影覆盖率 / FFN 显著性（OVGGT） |
| | **VGGT-Long / CUT3R** | 2025–2026 | 子图分段 Sim(3) 闭环（VGGT-Long）；循环空间状态压缩（CUT3R） |
| **2. 子图对齐与基础模型 SLAM** | **VGGT-SLAM 2.0 / ++** | 2025–2026 | 从 15-DoF $\text{SL}(4)$ 退化风险收束回稳健因子图 + 注意力层内零训练图像检索 |
| | **SALAD** | 2026 | **固定根尺度锚定（Fixed-Root Scale Anchoring）** + 三联相邻帧 **序列一致回环验证** |
| | **RetrieveVGGT** | 2025–2026 | 直接复用 Transformer 中间层 $Q\text{-}K$ 相关性作回环地点识别与分段采样 |
| | **MASt3R-SLAM / Splat-SLAM / ViPE** | 2025–2026 | 稠密射线匹配 + 二阶 Gauss-Newton 图优化 / 3D 高斯分段刚体回环校正 |
| **3. 长时 3D/2D 点追踪与再现** | **D4RT** | CVPR 2026 Best Paper | 全局编码后采用按需五元组查询 $q=(u,v,t_{\text{src}},t_{\text{tgt}},t_{\text{cam}})\mapsto\mathbf{P}$ |
| | **TAPNext++** | 2026 | 状态空间序列化追踪 + **Periodic-Roll 边界再入增强** + **`AJRD` 再检测评价指标** |
| | **Track-On2** | Late 2025 | 统一空间/上下文记忆库 $L_i$ + DINOv3 粗匹配 + **Top-$k$ 候选重排与精细偏置回归** |
| | **SpatialTrackerV2 / Any4D** | ICCV 2025 / CVPR | **Egocentric（相机系）/ Allocentric（世界系）显式解耦**，联合求解位姿、深度与 3D 轨迹 |
| | **TAPIP3D** | NeurIPS 2025 | 3D 空间持久化邻域 **N2N Attention**，绕开 2D 透视畸变进行跨轨迹协同 |
| | **St4RTrack / Point4D / AllTracker / CoTracker3** | 2025–2026 | 世界坐标双分支对齐；伪标签自监督一致性训练；4D 相关体与密集轨迹场 |
| **4. 动态解耦与免训练 4D 适配** | **Easi3R** | ICCV 2025 | 挖掘静态底座注意力图中的运动异常并重加权，实现免训练动态分割与相机-物体解耦 |
| | **PAGE-4D** | ICLR 2026 | 动力学感知聚合器与动态键软抑制，兼顾前景运动保留与背景位姿去干扰 |
| | **VGGT4D / MonST3R / MegaSaM** | 2025–2026 | 早期层 Gram 矩阵动态线索 + 投影梯度掩码；动态视频单目深度-位姿联合适配 |
| **5. 测试时训练与线性状态记忆** | **Titans / VideoTitans** | Google 2025–2026 | 短时滑窗注意力 + 参数化长时记忆，按 **Surprise（梯度/预测创新度）+ 遗忘衰减 $\eta$** 写入 |
| | **Gated DeltaNet / DeltaNet-2** | ICLR 2025–2026 | 门控 Delta 规则：**全局衰减 $\alpha_t$ + 精准子空间擦除 $(I-\beta_t k_t k_t^\top)$** 解决陈旧记忆覆盖 |
| | **LaCT / ETTT / TTT3R** | 2025–2026 | 大块并行快权重更新（Large Chunk TTT）+ 闭式置信度门控 $\beta_t$ 防状态崩溃 |

---

## 三、12 大模块化创新库（`M1`–`M12`）与代码精确映射

> 设计原则：每个模块均独立可控、支持 YAML 开关消融，并与现行核心管线解耦。

### 方向 A：长程 4D 几何稳定性与抗漂移

#### `M1`: Periodic Bidirectional GCR（周期性双向几何上下文重巩固）
- **状态**：✅ **已实现并过单测**（配置开关 `gcr.enabled`），待跑消融队列验证
- **灵感来源**：*LingBot-Map 2.0*（Geometric Context Reconsolidation）
- **核心问题**：传统外接图优化（PGO）只改输出轨迹不改内部缓存，新流式块继续读到已漂移的旧 `global_world_pts` 与旧锚点坐标。
- **核心配方**：
  1. 周期触发（每 `interval_chunks=6` 块）或由 `AnchorManager.detect_loop_anchors` 视觉回环触发 + 序列末尾清扫；
  2. 选取 $|R|\le 24$ 帧多样性关键帧（恒含帧 0、`M_stat` 与最新健康帧）送入冻结 $\pi^4$ `GeometryDecoder` 原生全局双向注意力做一次轻量重建；
  3. 关键帧处计算误差校正变换 $\Delta_f \in \text{Sim}(3)$，经李代数 $\mathfrak{sim}(3)$ 光滑测地插值传播给全部已提交帧 $\mathbf{T}_t \leftarrow \Delta_t \circ \mathbf{T}_t$；
  4. **直接重写内部状态**：将 $f \in R$ 的 `global_world_pts[f]`、`static_poses`、`static_world_samples` 与 `StaticTrajectoryBank` 原地覆盖为干净重巩固版本。
- **代码落点**：
  - [sim3_stitcher.py](file:///home/zbf/Desktop/codecode/asymstream_pi4/geometry/sim3_stitcher.py#L452-L492)（`interpolate_sim3_keyframes`）
  - [streaming_pipeline.py](file:///home/zbf/Desktop/codecode/asymstream_pi4/pipelines/streaming_pipeline.py#L102-L215)（`_select_gcr_keyframes`, `_run_bidirectional_gcr`）
  - [row5b_asymstream_gcr.yaml](file:///home/zbf/Desktop/codecode/configs/ablations/row5b_asymstream_gcr.yaml)
- **是否免训练**：是（0 参数训练）
- **预期影响指标**：显著压低千帧序列 `ATE_RMSE` / `RPE_trans` / `MTE_3D`；单次额外前向约 0.15s，整体 FPS 降幅 < 5%
- **潜在风险**：若 $\Delta_f$ 在强动态帧误拟合会整体扭曲历史块；因此已加入 `static_ratio >= 0.10`、`median_residual <= 0.25` 与 `|log(s)| <= 0.35` 三重门控。

#### `M2`: Fixed-Root Scale Anchoring + Sequence-Consistent Triplet Loop Verification
- **状态**：📋 待实现（高优先级，Wave 2）
- **灵感来源**：*SALAD* + *VGGT-SLAM 2.0* + *RetrieveVGGT*
- **核心问题**：50–99 个流式 chunk 之间主要误差来自**尺度随机游走（Scale Drift）**，且单帧静态锚点拟合易受瞬态遮挡/运动干扰。
- **核心配方**：
  1. **解耦固定根尺度锚定（SALAD）**：用当前块静态帧与第 0 帧共享 3D 静态点对的基准跨距比直接锚定尺度：
     $$\mathcal{S}_{\text{anchor}} = \frac{\|\mathbf{P}^{\text{ref}}_i - \mathbf{P}^{\text{ref}}_j\|_2}{\|\mathbf{P}^{\text{chunk}}_i - \mathbf{P}^{\text{chunk}}_j\|_2}$$
     并将各块估计到的局部 `Sim(3)` 尺度正则向 $\mathcal{S}_{\text{anchor}}$ 收敛，消除旋转/平移拟合与尺度噪声互相放大；
  2. **三联时序回环验证**：触发回环或 GCR 校验时不再用单帧 $f$，而是取相邻三联帧 $(f-1, f, f+1)$ 与历史静态锚点邻域成组对齐，同时比较 DINOv3 原型与 $\pi^4$ `GeometryDecoder` 浅层/深层 $Q\text{-}K$ 内部相关性得分。
- **代码落点**：
  - [sim3_stitcher.py](file:///home/zbf/Desktop/codecode/asymstream_pi4/geometry/sim3_stitcher.py)（`align_chunk` 新增 `scale_anchor_target` 正则项）
  - [anchor_manager.py](file:///home/zbf/Desktop/codecode/asymstream_pi4/memory/anchor_manager.py)（`detect_loop_anchors` 三联帧投票 + `RetrieveVGGT` QK 余弦）
- **是否免训练**：是
- **预期影响指标**：稳定降低长视频 `ATE_RMSE` 与 `sim3_scale` 方差，提高回环检测查准率（降低误触发）
- **潜在风险**：纯前进直线无重合视角场景不应强锁远根尺度，仅当存在稳定静物共视（`static_ratio >= 0.25`）时激活。

#### `M3`: Compact Static Trajectory Bank（`M3a`）+ Camera Register Token Pool（`M3b`）
- **状态**：✅ `M3a` 已实现（`asym_kv.inject_static_trajectory_bank`）；📋 `M3b` 极轻量可扩展（Wave 1）
- **灵感来源**：*LingBot-Map 1.0/2.0*（三层记忆 + 高层分层注入）+ *WinT3R*（Camera Token Pool）
- **核心配方**：
  - **`M3a`（已落地）**：从已淘汰关键帧提取空间四象限分层静态置信最高的 16 个地标 token（上限 512 token），仅注入 $\pi^4$ `GeometryDecoder` 高层跨帧对齐循环（loop `8–13`），底层（loop `0–7`）保持纯净，并施加 `static_bank_logit_bias = -0.5`；
  - **`M3b`（WinT3R 相机寄存器池增强）**：$\pi^4$ 每帧原生前 5 个 token（`geometry[:, :5]` / `features[:, :5]`）直接对接 `CameraHead` 与全局尺度！把多达 **50 个历史关键帧的前 5 个 Register Token** 打包存入 `StaticTrajectoryBank`（仅 `50 × 5 = 250 tokens`，不到 1 帧空间切片的一半），注入高层注意力的同时保护历史位姿分布，代价几乎为零。
- **代码落点**：
  - [asym_kv_routing.py](file:///home/zbf/Desktop/codecode/asymstream_pi4/memory/asym_kv_routing.py#L510-L618)（`StaticTrajectoryBank`）
  - [pi4_adapter.py](file:///home/zbf/Desktop/codecode/asymstream_pi4/pi4_adapter.py#L406-L560)（`run_geometry` 分层注入）
  - [row5c_asymstream_gcr_trajbank.yaml](file:///home/zbf/Desktop/codecode/configs/ablations/row5c_asymstream_gcr_trajbank.yaml)
- **是否免训练**：是
- **预期影响指标**：在强转弯与长回环中改善 `RPE_rot_deg`、`ATE_RMSE` 与 `AbsRel`
- **潜在风险**：$\pi^4$ 在预训练时只见过每帧自带的完整空间 patch，跨帧只注稀疏 token 若权重过高会轻微干扰 `FlashAttention` 分布，需消融调小 `static_bank_logit_bias`（如 `-0.5` / `-1.0`）。

#### `M4`: Surprise-Driven Episodic Anchor & GCR Triggering
- **状态**：📋 待实现（Wave 2）
- **灵感来源**：*Titans / VideoTitans*（惊奇度驱动的长期情景记忆写入与动量平滑）
- **核心问题**：固定每 `6` 块触发 GCR 或按固定 80 帧间隔晋升 `M_stat`，在静止/慢速段浪费算力，在相机急转或尺度突变段又触发偏晚。
- **核心配方**：为每个到达块 $k$ 定义无训练**几何惊奇度（Geometric Surprise）**：
  $$\text{surprise}_k = w_1 \cdot \text{median\_residual}_k + w_2 \cdot |\log s_k| + w_3 \cdot (1 - \max_a \cos(\phi_k, \phi_a)), \quad S_k = \eta S_{k-1} + (1-\eta)\,\text{surprise}_k$$
  当惊奇度 $S_k > \tau_{\text{surp}}$ 且当前帧静物比例足够时，立即向 `M_stat` 与 `StaticTrajectoryBank` 写入新关键帧并触发局部/全局 `GCR`；低惊奇冗余帧直接跳过写入。
- **代码落点**：[anchor_manager.py](file:///home/zbf/Desktop/codecode/asymstream_pi4/memory/anchor_manager.py) + [streaming_pipeline.py](file:///home/zbf/Desktop/codecode/asymstream_pi4/pipelines/streaming_pipeline.py)
- **是否免训练**：是
- **预期影响指标**：等算力下提高有效关键帧信息密度，降低长视频平均耗时的同时稳住 `ATE` 与 `AbsRel`。

---

### 方向 B：吞吐提速与超长上下文扩展

#### `M5`: 3-Part Token Partitioning & Bipartite Soft Token Merging
- **状态**：📋 待实现（Wave 2，主攻加速 2–4×）
- **灵感来源**：*FastVGGT*（ICLR 2026）+ *HTTM*（Head-wise Temporal Token Merging）
- **核心问题**：$\pi^4$ `GeometryDecoder` 有 16 轮全局自注意力，每块 $64 \times 1029 \approx 65,856$ 个 token 的 $O(N^2)$ 计算是当前 `~2.4 FPS` 速度瓶颈主因；`FastVGGT` 指出中间全局层存在严重 **Token Collapse**。
- **核心配方**：在 `GeometryDecoder` 第 2–13 轮（保留首尾层完整精度），按 FastVGGT 三分区对历史与重叠非核心帧空间 patch 进行免训练**二分图软合并（Bipartite Soft Merging）**：
  1. **保护区 1（Global Reference）**：第 0 帧及全部 Register Token（`[5]`）100% 保留；
  2. **保护区 2（Salient Static Details）**：高静态置信 + 高 FFN 显著性纹理边缘保留；
  3. **合并区（Redundant Background）**：将其余高冗余静态背景按 2:1 / 4:1 成对合并（Key/Value 均值并保留合并数加权 $\log m_j$ 作为 `key_bias`），再在 readout 前 unmerge 恢复稠密分辨率。
- **代码落点**：[asym_kv_routing.py](file:///home/zbf/Desktop/codecode/asymstream_pi4/memory/asym_kv_routing.py) + [pi4_adapter.py](file:///home/zbf/Desktop/codecode/asymstream_pi4/pi4_adapter.py#L419-L510)
- **是否免训练**：是
- **预期影响指标**：`mean_fps` 预期从 `2.4` 提至 **`5–8+ FPS`**（2–3×），VRAM 略降，深度与位姿保持近无损
- **潜在风险**：若合并掉 `chunk_new` 的高频区域，会损害局部点云细节与跟踪精度——**务必只对 `historical_local_mask` 和低显著纹理背景做合并，不动 `new_indices` 细节**。

#### `M6`: High-$K_{\text{static}}$ Pruned Key-Diversity Anchors
- **状态**：📋 待验证（基础设施已在 `pi4_adapter.py` 中就绪，仅需对照消融）
- **灵感来源**：*InfiniteVGGT*（Jan 2026）
- **核心洞察（来自我们前序排雷经验的修正）**：我们之前在 `k_static = 4` 上开 `geo_keep_ratio = 0.35` 效果变差，是因为 4 帧原本就不挤、`keep_ratio` 剪少了背景上下文；但若结合 InfiniteVGGT 原意——**将 `k_static` 从 4 提到 12–16 帧、同时对历史锚点帧开启 per-head `geo_keep_ratio = 0.25–0.35`**——总计算 token 量不变（甚至更少），却能把全局静态锚点覆盖的历史视角基线从 4 个点扩大到 12–16 个均匀分布视角！
- **代码落点**：仅通过新建消融 YAML（设置 `window.k_static: 12`, `window.chunk_new: 40`, `asym_kv.geo_keep_ratio: 0.35`）即可零代码修改直接测试！
- **是否免训练**：是
- **预期影响指标**：大幅提升多转折长走廊（`cab_e_3rd`、`dancingroom1`）的 `ATE_RMSE` 与视角重定位稳健性。

---

### 方向 C：强动态前景抗干扰（Dynamic Disentanglement）

#### `M7`: High-Dynamic 2-Pass Geometry Disentanglement
- **状态**：📋 待实现（Wave 1 高 ROI！）
- **灵感来源**：*Easi3R*（ICCV 2025）+ *PAGE-4D*（ICLR 2026）+ *VGGT4D*
- **核心问题（精准命中当前代码盲区）**：在 [streaming_pipeline.py](file:///home/zbf/Desktop/codecode/asymstream_pi4/pipelines/streaming_pipeline.py#L131-L163) 中，`run_geometry` 在第 1 步执行，而 `run_motion_mask_cached` 在第 2 步才算出当前块 `new_indices` 的 Hiera 动力学掩码！这导致 **`new_indices` 在首次进入 `GeometryDecoder` 时，`_gather_dyn_and_conf_patches` 取不到其动态掩码（全部当 0 处理）**，大面积运动前景（多人跳舞 `dancingroom`、多人走动 `walking_rpy`）会把当前块的局部位姿与尺度拉偏。
- **核心配方**：
  1. 先走正常第 1 遍算出 `MotionMask`（所有 `new_indices` 的高质量 1024×1024 动态掩码已经写入 `motion_mask_cache` 并缓存了 DINOv3 `tokens`）；
  2. 若当前块动态像素占比触发高动态阈值（如 `float((dyn_chunk[new_local] > 0.5).mean()) > 0.20`），**直接复用已缓存的 DINOv3 encoder tokens + geo_conf + 刚算出的完整 `MotionMask`**，重跑 `GeometryDecoder` 第 2–15 轮（跳过耗时的 DINOv3 编码与 MotionMask/MotionDecoder，耗时仅 ~0.10–0.14s）；
  3. 用第二遍全动态感知抑制后的无偏 `local_points`、`camera_poses` 重算 Sim(3) 拼接与锚点更新！
- **代码落点**：[pi4_adapter.py](file:///home/zbf/Desktop/codecode/asymstream_pi4/pi4_adapter.py)（`run_geometry`）+ [streaming_pipeline.py](file:///home/zbf/Desktop/codecode/asymstream_pi4/pipelines/streaming_pipeline.py#L130-L178)
- **是否免训练**：是
- **预期影响指标**：专门大幅拉低强动态序列（`TUM walking_rpy / halfsphere`、`Bonn crowd / balloon`）的 **`ATE_RMSE`** 与 **`RPE_rot_deg`**，并提升被遮挡背景深度 `AbsRel`
- **潜在风险**：若动态掩码阈值设太低（所有帧都跑两遍），FPS 会下降 ~25%；设为 `mean_dyn > 0.20` 只在高动态关键块自适应触发，开销极小。

---

### 方向 D：长时 3D 点追踪、再现恢复与 Tier-2 结构升级

#### `M8`: Multi-Template Unified Appearance Memory + Top-$k$ Z-Buffer Re-Ranking
- **状态**：📋 待实现（Wave 3）
- **灵感来源**：*Track-On2*（2025）
- **核心问题**：当前 `AnchorManager` 为每个追踪点仅存 1 份 `origin_tokens`（第 0 帧）与 1 份 `refresh_dino_tokens`。当行人侧身转至 180°、衣物褶皱变化或光照剧变再现时，仅靠两份模板容易漏重捕获或误锁到相似行人。
- **核心配方**：
  1. 为每组追踪点在 `AnchorManager` 中维护长度 $L_i=6$ 的**多样化外观模板池**（覆盖刚体初始视角、不同视角余弦区间内的最新高置信表观特征），再现打分改为对模板库取最大相似度 $\max_{\ell \in [1..L_i]} \langle \mathbf{f}_t, \mathbf{f}^{(\ell)}\rangle$；
  2. 对 `TrackingHead` 输出的 Origin 与 Refresh 两条候选轨迹（及局部窗口 Top-$k$ 邻域像素峰），构造结合 **外观最大匹配度 × 局部 Z-Buffer 深度自洽度 $\exp(-|\Delta z|/\tau)$ × 运动平滑先验** 的联合重排评分，替代当前简单的 `1.25 * sc_r` 单一硬门槛。
- **代码落点**：[anchor_manager.py](file:///home/zbf/Desktop/codecode/asymstream_pi4/memory/anchor_manager.py) + [streaming_pipeline.py](file:///home/zbf/Desktop/codecode/asymstream_pi4/pipelines/streaming_pipeline.py#L430-L530)
- **是否免训练**：是
- **预期影响指标**：提升 `PointOdyssey` 大尺度形变与旋转场景的 **`aj_3d_reapp`**、**`oa_reapp`** 与 **`survival_3d`**。

#### `M9`: Gated DeltaNet Surgical-Erasure Associative Memory（Tier-2 核心升级）
- **状态**：📋 待实现（Wave 3，Tier-2 神经网络结构重大创新）
- **灵感来源**：*Gated DeltaNet / Gated DeltaNet-2*（ICLR 2025 / 2026）
- **核心问题**：当前 Tier-2 [ssm_refiner.py](file:///home/zbf/Desktop/codecode/asymstream_pi4/models/ssm_refiner.py#L175-L262) 中的 `SelectiveDiagonalSSMBlock` 使用纯加性对角递推 $h_t = a_t \odot h_{t-1} + b_t$。在长遮挡期间，若前一块接缝留有错位残余，单纯指数衰减需要很长步长才能冲刷掉脏状态；而在刚再现的一帧，又需要立刻保留先前速度特征同时“精准擦除错位坐标分量”。
- **核心配方**：在保留 $O(1)$ 流式步进的前提下，将对角 SSM 替换或与 **Gated DeltaNet** 关联矩阵记忆块融合：
  $$\mathbf{S}_t = \alpha_t\,\mathbf{S}_{t-1}\left(\mathbf{I} - \beta_t\,\mathbf{k}_t\mathbf{k}_t^\top\right) + \beta_t\,\mathbf{v}_t\mathbf{k}_t^\top, \qquad \mathbf{y}_t = \mathbf{S}_t\,\mathbf{q}_t$$
  其中在训练与推理时，**可见期与接缝稳定期 $\beta_t$ 自适应增大**以精准投影擦除旧键对应的过时位姿偏差、写入新 3D 锚定速度；**遮挡期 $\beta_t \to 0,\,\alpha_t \to 1$** 自动退化为高保真记忆保持器，保护再现前的运动惯性与初始锚定信息！
- **代码落点**：[ssm_refiner.py](file:///home/zbf/Desktop/codecode/asymstream_pi4/models/ssm_refiner.py#L175-L410)（新增 `GatedDeltaNetBlock`，支持块并行 Chunkwise 训练与 $O(1)$ `forward_step` 流式推理及 `test_ssm_refiner.py` 数值等价校验）。
- **是否免训练**：需训练（约 5–8M 轻量精修器参数）
- **预期影响指标**：直接强化长遮挡后的纠偏能力，预期显著提升 Tier-2 `aj_3d_reapp`、`mte_3d` 与接缝平滑度。

#### `M10`: Egocentric / Allocentric Coordinate Decoupling
- **状态**：📋 待实现（Wave 3）
- **灵感来源**：*SpatialTrackerV2*（ICCV 2025）+ *Any4D*（CVPR）+ *TAPIP3D*（NeurIPS 2025）
- **核心问题**：目前 `build_tier2_refiner_features` 直接把世界系坐标位移 `rel_xyz = t3d - origin_xyz` 喂给 SSM；当相机走出 20 米大走廊或场景尺度倍数变化时，绝对世界差分的量纲极大漂移，影响网络跨数据集（`PointOdyssey -> Bonn/TAPVid3D`）泛化，且 Z-buffer 深度偏差是在相机系算的，尺度不一致。
- **核心配方**：在 Tier-2 特征与残差预测中显式解耦两套坐标系：
  - **Egocentric 分支特征（相机归一化系）**：相机系深度 $z_{\text{cam}}$、归一化 Z-buffer 相对残差 $\Delta z / \max(z_{\text{recon}}, 0.1)$、像平面速度 $(\Delta u, \Delta v)$ 与视角余弦变化；
  - **Allocentric 分支协同（局部去中心化世界系）**：`Spatial3DNeighborhoodCoupler` 内只传入局部 3D $k$-NN 相对几何边向量（已在代码中具备），输出端分别预测**相机系对数深度修正 $\Delta \log z_{\text{cam}}$**（比直接回归 3D $x,y,z$ 更贴合射影几何，天然对齐 2D 射线！）与**世界系刚体微调 $\Delta \mathbf{p}_{\text{world}}$**。
- **代码落点**：[ssm_refiner.py](file:///home/zbf/Desktop/codecode/asymstream_pi4/models/ssm_refiner.py#L104-L172) + [cache_tier2_features.py](file:///home/zbf/Desktop/codecode/scripts/cache_tier2_features.py)
- **是否免训练**：需随 Tier-2 一并重缓存训练
- **预期影响指标**：显著提升 `mte_3d`、`apd_3d` 以及未见真实场景（如 `TAPVid-3D` / `Bonn`）的零样本泛化表现。

#### `M11`: Periodic-Roll 长遮挡模拟增强 + `AJRD` 国际标准再检测指标
- **状态**：📋 待实现（Wave 3）
- **灵感来源**：*TAPNext++*（2026）
- **核心配方**：
  1. **Periodic-Roll & Synthesized Drift Augmentation**：在 `CachedTier2TrackDataset` 训练采样 `256–512` 帧窗时，随机切分出 40–160 帧遮挡片段，人工在接缝处注入有界高斯平移/深度漂移并在出界边缘构造类似 TAPNext++ `Periodic-Roll` 的再现回归样本，强迫 SSM + `Spatial3DNeighborhoodCoupler` 学会跨块纠偏与借邻域重对齐；
  2. **`AJRD`（Re-Detection Average Jaccard）评测指标对齐**：在 `tracking_metrics.py` 中严格对齐 TAPNext++ 定义、补充全分位阈值的 `AJRD` 指标，使论文评测口径与 2026 最新点追踪工作完全对齐。
- **代码落点**：[cached_tracks.py](file:///home/zbf/Desktop/codecode/asymstream_pi4/datasets/cached_tracks.py) + [tracking_metrics.py](file:///home/zbf/Desktop/codecode/asymstream_pi4/evaluation/tracking_metrics.py)
- **是否免训练**：增强用于 Tier-2 训练；指标零训练开销。

#### `M12`: Hybrid Chunk-TTT Parametric Memory + On-Demand Cross-Chunk Query Head
- **状态**：🔬 前沿探索储备（Wave 4）
- **灵感来源**：*LoGeR*（Chunk 间参数化 TTT）+ *LaCT*（Large Chunk TTT）+ *D4RT*（CVPR 2026 Best Paper 按需点查询原语）
- **核心设想**：面向万帧超长视频极限场景：
  1. 以 `chunk_new = 44` 为一个天然 **Large Chunk（~44×1024 ≈ 45k tokens）**，在 chunk 边界用 LaCT 方式一次并行更新一组轻量快权重（Fast Weights MLP 压缩跨千米大场景的尺度与重力先验）；
  2. 为任意时间点 $t_q$ 丢失的点提供 `D4RT` 风格轻量跨块按需交叉注意力重查询头：$q=(u,v,t_{\text{src}},t_{\text{tgt}}) \mapsto (\mathbf{P}_{\text{world}}, \text{vis})$，彻底摆脱 64 帧推理窗口内部追踪的显存边界制约。
- **代码落点**：新增 `asymstream_pi4/models/chunk_ttt_memory.py` 与可选查询头。

---

## 四、4 波次实验与组合寻优路线图

> 基本工作流：**先跑完当前后台 `PointOdyssey test` 基线（`Row 2/3/4`）→ 用单点消融数据说话 → 正向收益叠加、负向剔除 → 在最强 Tier-1 底座上重提缓存训 Tier-2**。

| 实验波次 | 纳入模块组合 | 重点解决目标 | 主要验证数据集 | 判定保留标准 |
| :--- | :--- | :--- | :--- | :--- |
| **Wave 1**（纯免训练、最高 ROI） | `M1 (GCR)` + `M3b (CamReg Pool)` + `M7 (High-Dyn 2-Pass)` | 大幅压低长程 `ATE_RMSE` 与强动态前景干扰 | `TUM Dynamics` (4)、`Bonn` (8)、`PointOdyssey test` (13) | `TUM ATE` 逼近 `row1`（`<0.035`）；`PointOdyssey test ATE` 较 `0.1495` 降 ≥ 40% 且 `aj_3d >= 0.50` |
| **Wave 2**（锚点升级与 2–4× 加速） | `M2 (SALAD + Triplet Loop)` + `M4 (Titans Surprise)` + `M5 (FastVGGT Merging)` + `M6 (High-K Pruned)` | 消除尺度游走、智能触发、将速度从 `2.4 FPS` 推向 `5+ FPS` | 同 Wave 1 | `FPS` 显著提升（`>= 4.5 FPS`）且 `ATE / AbsRel / AJ_3D` 不明显回退 |
| **Wave 3**（最强底座 + 新一代 Tier-2） | 基于 Wave 1–2 胜出组合重构 Tier-1 底座 + 重提 `PointOdyssey train` 缓存；叠加 `M8 + M9 (Gated DeltaNet) + M10 (Ego/Allo) + M11` | 把追踪总精度 `aj_3d`、长遮挡再现 `aj_3d_reapp/AJRD` 和 `mte_3d` 推到全表最优 | `PointOdyssey val/test` + `TUM/Bonn selfsup` (+ `Dynamic Replica` / `Stereo4D`) | `row6` 必须严格优于胜出 Tier-1 底座的所有关键追踪与再现指标 |
| **Wave 4**（论文投稿终局组合定型） | 必要时引入 `M12` 探索 + 完整逐项模块拆解消融表 + 外部基线（`LingBot-Map 2.0 / CUT3R / SpatialTrackerV2` 等）同台对比 | 生成顶会投稿主表（Table 1–3）与消融表 | 全评测基准（`TUM`, `Bonn`, `Sintel`, `PointOdyssey`, `TAPVid-3D`, `Long3D`） | 每个保留模块均有统计显著的正边际贡献 |

---

## 五、已排雷的反面经验清单（严禁重复踩坑）

1. ❌ **不要在 `k_static = 4` 的小锚点池上强行开启 `geo_keep_ratio < 1.0`**：此前实测将 4 帧静态锚点硬剪枝 35%/65% 会丢失背景视差信息，使 `TUM ATE` 劣化（`0.040–0.048`）；只有在 **`k_static >= 12`（即 `M6`）** 扩展帧池时才配套使用键多样性剪枝。
2. ❌ **不要用 VGGT4D 零样本 QK 矩阵替换 Hiera `MotionMask`**：实测零样本 QK 掩码噪声远大于冻结 $\pi^4$ 自带的 1024×1024 Hiera `MotionMask`（`0.0304` vs `0.0282`），保持 `enable_zeroshot_qk_prior: false`。
3. ❌ **不要盲目启用外部 1-frame Post-hoc `Sim3PoseGraphOptimizer`**：已在 `walking_rpy` 验证过，孤立 1 帧回环边只拉扯外部姿态而不修正内部缓存，会撕裂 chunk 边界，保持默认 `enable_pose_graph_opt: false`，改用 **`M1` 内部双向重巩固 `GCR`** 解决闭环漂移。
4. ❌ **不要把 `track_from_query_frame`（refresh 分支）喂进含远端非连续 `M_stat`/`M_dyn` 的大混杂窗**：会引发 `Pi4.tracker.head` 循环卷绕伪影，refresh 分支必须严格限定在 `[overlap + new]` 连续局部滑窗内并同窗刷新 `MotionDecoder` 特征（已修复验证：`PointOdyssey sample` `mte_2d` 从 `12.28 px` 直降至 `3.78 px`）。
5. ❌ **不要在做 Sim(3) 对齐前用纯重叠区位姿盲目 pre-filter 静态锚点**：此前实测强行过滤会破坏 `walking_rpy` 的全局对齐（`0.0823 -> 0.1002`），保持直接对 `overlap U static_anchors` 做 Huber-IRLS 加权 Sim(3) 求解。
