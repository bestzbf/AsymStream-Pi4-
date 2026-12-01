# AsymStream-Pi4：完整模型架构与核心创新说明

> 本文档系统总结 **AsymStream-Pi4** 的端到端网络结构、数学公式、模块化创新（Tier-1 冻结底座流式重构 + Pose-Anchored GCR + Clean $\operatorname{Sim}(3)$ + Tier-2 $O(1)$ 显存流式精修）以及精确的代码与消融配置映射。所有模块均已落地并通过 62 项 CPU 单元测试验证。

---

## 1. 整体系统架构图

```mermaid
flowchart TD
    IN["输入流式单目视频 RGB [T, 3, H, W] + 可选查询点 (u, v, t_q)"] --> WIN["HybridWindowScheduler\n有界滑窗 |V_k| <= W_max <= 64\n(T <= W_max 时单块直通)"]
    WIN --> ENC["冻结 DINOv3 Encoder + BF16 LRU Cache\n(单帧仅编码一次)"]

    ENC --> GEO["Geometry Branch (冻结 Pi4 GeometryDecoder)\n• 逐头非对称静态 KV 路由\n• 零均值 PAGE-4D 动态键软抑制\n• StaticTrajectoryBank + Camera Register Pool\n• 高动态两阶段重跑 / FastVGGT 保护合并"]
    ENC --> MOT["Motion Branch (冻结 Pi4 MotionDecoder + Hiera MotionMask)\n• QueryTokenBank (Origin 保护 + TTT 门控刷新)\n• 保护前景动态区与查询邻域的 KV 路由"]

    GEO --> SIM3["Dynamic-Masked Sim(3) Stitcher\n• 逆深度加权 1/(d^2+1)\n• 重叠帧相机姿态三脚架一致性\n• 无偏尺度估计 + 重叠区 SE(3) SLERP 融合"]
    MOT --> SIM3

    SIM3 --> GCR["Pose-Anchored Bidirectional GCR\n• 质量感知时间分桶 + 已验证回环关键帧 (|R| <= 60)\n• 相机局部坐标系静态几何验收 + 低视差保尺度\n• 精确位姿锚定轨迹形变 (严格射线重投影不变)\n• 原地重写全局工作记忆与 StaticTrajectoryBank"]

    MOT --> TRK["Persistent Multi-Anchor 3D Tracker\n• Origin + Refresh 双锚融合\n• DINOv3 多模板外观库 + Z-Buffer 候选重排\n• 稀疏优先 GPU 3D 提升 (_sample_and_lift_sparse_tracks_gpu)"]
    GCR --> TRK

    TRK --> T2["Tier-2 O(1)-VRAM Streaming Dual-State Refiner (~5M 参数)\n• 12 维几何/Z-Buffer/外观/真实接缝特征\n• SelectiveDiagonalSSM (Kogge-Stone) 或 Chunkwise WY GatedDeltaNet\n• 3D k-NN + Virtual-Track N2N 空间耦合\n• 清晰帧保护门控 + 物理 Z-Buffer & 认知不确定度可见性融合\n• forward_streaming(chunk_size=256) 恒定 O(1) 显存"]

    GCR --> OUT_GEO["全局 4D 重建输出\nCamera Poses [T,4,4] + Dense Depth [T,H,W]"]
    T2 --> OUT_TRK["长时 3D 追踪输出\nRefined 3D Tracks [N,T,3] + Calibrated Visibility [N,T]"]
```

---

## 2. 核心设计理念与双层范式

原版 $\pi^4$（`arXiv:2611.23144`）采用全帧双向全局注意力，显存随帧数 $T$ 超线性增长（$T=2{,}540$ 需 `87.6 GiB`，$T=4{,}325$ 需 `147.8 GiB`），在消费级 24 GB GPU 上完全 OOM，且超过训练上下文上限（64 帧）后出现注意力稀释。

**AsymStream-Pi4** 提出**「冻结底座非对称双流 + 位姿锚定双向重巩固 + 轻量 $O(1)$ 状态空间精修」**两层架构：
- **Tier-1（100% 冻结 $\pi^4$，0 参数训练）**：在严格有界窗口 $|V_k| \le 64$ 内完成几何与运动的非对称 KV 路由、干净重叠 $\operatorname{Sim}(3)$ 拼接、位姿锚定双向 GCR 闭环与双锚稀疏 3D 追踪，显存恒定 `~4.5–5.5 GiB`。
- **Tier-2（仅 ~5M 可训练参数，冻结底座特征上离线多域训练）**：基于真实动态接缝、物理 3D Z-Buffer 深度残差与 DINOv3 外观特征，采用 $O(1)$ 隐状态递推的跨块双态精修网络（SSM / GatedDeltaNet + 3D N2N 空间耦合），专门解决跨块轨迹跳变、极端长遮挡漂移与物理遮挡判别，推理时逐块传递隐状态保持全程 $O(1)$ 显存。

---

## 3. 六大核心结构创新详解

### 创新 1：有界混合窗调度与双分支非对称注意力路由（Tier-1）
- **代码落点**：
  - [`asymstream_pi4/memory/window_scheduler.py`](../asymstream_pi4/memory/window_scheduler.py)（`HybridWindowScheduler`）
  - [`asymstream_pi4/memory/anchor_manager.py`](../asymstream_pi4/memory/anchor_manager.py)（`AnchorManager`）
  - [`asymstream_pi4/memory/asym_kv_routing.py`](../asymstream_pi4/memory/asym_kv_routing.py)（`QueryTokenBank`, `StaticTrajectoryBank`, `flash_sdpa_with_rank1_key_bias`）
  - [`asymstream_pi4/pi4_adapter.py`](../asymstream_pi4/pi4_adapter.py)（`FrozenPi4Adapter`）
- **核心结构**：
  1. **有界混合上下文窗**：每步构造 $V_k = M_{\text{stat}} \cup M_{\text{dyn}} \cup O_k \cup C_k$，严格保证 $|V_k| \le W_{\max} \le 64$；当视频总长 $T \le W_{\max}$（如 Sintel 20–50 帧）时触发 `single_chunk_if_fits` 单块直通，彻底消除短片人为接缝。
  2. **共享 DINOv3 BF16 LRU 缓存**：每帧仅过一次冻结 DINOv3 编码器，后续作为重叠帧、锚点帧或 GCR 关键帧复用时直接命中缓存。
  3. **Geometry vs Motion 非对称注意力路由**：
     - **Geometry 分支（静态优先）**：通过零均值 **PAGE-4D 动态键软抑制**对历史/动态前景 patch 施加 logit 偏置 $-\lambda_{\text{dyn}} (d_{t,p} - \bar{d}_t)$（保护前 5 个 Camera Register Token 偏置恒为 0，且保持每帧 softmax 分布配分和稳定），防止大面积动态前景拉偏相机位姿；可选在高层注入 `StaticTrajectoryBank` 静态地标与 WinT3R 相机寄存器池。
     - **Motion 分支（动态与查询优先）**：保护高动态 patch 与查询邻域 patch，并通过 **`QueryTokenBank`** 注入长期查询特征，支持 **Origin 槽位永久保护** 与 **TTT 置信度门控刷新**（`update_ttt_gated_refresh`），防止长遮挡漂移污染源外观。
  4. **高动态两阶段重跑 & 保护式 Token 合并**：当新到块动态比例超过阈值时利用首轮估算出的 `MotionMask` 二次重跑干净几何（`enable_high_dyn_twopass`）；可选启用 FastVGGT 保护首帧/新帧/显著区域的令牌合并加速（`enable_fastvggt_token_merge`）。

---

### 创新 2：逆深度加权与重叠姿态一致的动态掩码 $\operatorname{Sim}(3)$ 拼接
- **代码落点**：
  - [`asymstream_pi4/geometry/sim3_stitcher.py`](../asymstream_pi4/geometry/sim3_stitcher.py)（`DynamicMaskedSim3Stitcher`, `solve_weighted_sim3`, `blend_se3_pose`, `compute_salad_root_scale`, `Sim3PoseGraphOptimizer`）
  - [`asymstream_pi4/pipelines/streaming_pipeline.py`](../asymstream_pi4/pipelines/streaming_pipeline.py)（Chunk Alignment & Overlap Commit）
- **解决的痛点**：纯点云最小二乘 $\operatorname{Sim}(3)$ 在远景（20–30 m）存在数百倍误差杠杆，且在动态场景中人为向 `scale=1` 收缩（`lambda_scale_prior > 0`）或混入无共视远距锚点会导致接缝处出现几十厘米断层与 `RPE` 暴涨。
- **核心结构**：
  1. **动态掩码 + 逆深度平方加权**：仅在静态高置信区域估计 $\operatorname{Sim}(3)$，并按点到相机中心的距离加权：
     $$w_i \propto \mathbb{I}(d_i < \tau_{\text{motion}}) \cdot (1 - d_i) \cdot c^{\text{src}}_i c^{\text{dst}}_i \cdot \frac{1}{\|p^{\text{src}}_i - c_{\text{cam}}\|^2 + 1}$$
  2. **尺度自适应重叠相机姿态三脚架一致性（IRLS 联合求解）**：在每次 Huber-IRLS 迭代中，利用当前尺度估计 $s^{(r)}$ 为每个重叠帧相机 $m \in O_k$ 构造相机中心与三轴虚拟对应点：
     $$\big(c^{\text{src}}_m,\; c^{\text{dst}}_m\big),\qquad \big(c^{\text{src}}_m + r_0 R^{\text{src}}_m e_j,\; c^{\text{dst}}_m + (s^{(r)} r_0) R^{\text{dst}}_m e_j\big)_{j=1,2,3}$$
     该构造对任意真实尺度 $s^*$ 保持**精确零偏差**，同时用零深度噪声的重叠相机中心与朝向锁死接缝位姿。
  3. **无偏尺度估计与重叠区 $\operatorname{SE}(3)$ 平滑融合**：`row5g/row6d` 设 `lambda_scale_prior = 0.0`、`align_overlap_only = true`（顺序拼接只用高共视重叠帧，全局闭环交由 GCR），并在重叠区同时对世界点云线性融合、对相机位姿做 SLERP + 平移线性融合（`blend_se3_pose`）。

---

### 创新 3：位姿锚定双向几何上下文重巩固（Pose-Anchored Bidirectional GCR）
- **代码落点**：
  - [`asymstream_pi4/geometry/sim3_stitcher.py`](../asymstream_pi4/geometry/sim3_stitcher.py)（`warp_trajectory_to_keyframe_poses`）
  - [`asymstream_pi4/pipelines/streaming_pipeline.py`](../asymstream_pi4/pipelines/streaming_pipeline.py)（`_select_gcr_keyframes`, `_verify_pose_gcr_keyframe`, `_run_bidirectional_gcr`）
- **核心动机**：$\pi^4$ 在训练窗口内（$|R| \le 60 \le 64$ 帧）原生双向注意力具有极高的全局一致性（甚至在 3,600+ 帧超长视频上避免全帧注意力的 OOD 稀释）。周期性抽取有界关键帧集 $R$ 做一次轻量双向重建（仅 `~5.5 GiB` 显存、`~1.5 s`），直接消除千帧累计漂移并重写内部缓存。
- **核心结构**：
  1. **质量感知分桶 + 回环关键帧选择**：强制保留首帧 $0$、当前末帧 $T_{\text{end}}-1$ 与已验证 `static_anchors`，将 $[0, T_{\text{end}}-1]$ 均分为至多 `60` 个时间桶，每桶挑选静态置信最高 $(1 - \bar{d}_t)\bar{c}_t$ 的帧，自动避开模糊或大面积遮挡帧。
  2. **相机局部坐标系几何验收门控 + 低视差保尺度**：
     - 在每个关键帧自身相机坐标系下检验局部 3D 相对残差 $\operatorname{median} \frac{\|s_f p_{\text{local}}^{\text{cur}} - p_{\text{local}}^{\text{recon}}\|}{\max(\|p_{\text{local}}^{\text{recon}}\|, 0.25)}$（不受合法大回环全局漂移误杀，但能精准拦截崩坏关键帧）与尺度跳变 $|\log s_f| \le \tau_s$；
     - 当相机轨迹跨度 $< 0.05\text{ m}$（静态/低视差场景）或静态比例不足时保持原局部尺度 $s_f = 1.0$；整轮通过验收的关键帧不足 `40%` 时安全拒绝本次更新。
  3. **精确位姿锚定轨迹形变（零原点杠杆下垂 + 严格射线不变）**：
     对任意位于相邻验收关键帧 $[f_j, f_{j+1}]$ 之间的帧 $t$（插值权重 $w = \frac{t - f_j}{f_{j+1} - f_j}$）：
     $$\Delta R(t) = \operatorname{SLERP}(\Delta R_j, \Delta R_{j+1}; w), \quad s(t) = \exp\!\big((1-w)\log s_j + w\log s_{j+1}\big)$$
     $$c_{\text{new}}(t) = (1-w)\Big[c^{\text{tgt}}_j + s(t)\Delta R_j(c^{\text{cur}}_t - c^{\text{cur}}_{f_j})\Big] + w\Big[c^{\text{tgt}}_{j+1} + s(t)\Delta R_{j+1}(c^{\text{cur}}_t - c^{\text{cur}}_{f_{j+1}})\Big]$$
     并导出逐帧世界变换 $\Delta_t = (s(t), \Delta R(t), c_{\text{new}}(t) - s(t)\Delta R(t) c^{\text{cur}}_t)$ 同步更新 `global_local_pts`、`out_3d`、`ref_3d` 与 `StaticTrajectoryBank`：
     - **关键帧精确重合**：$\Delta_{f_j}(P^{\text{cur}}_{f_j}) \equiv P^{\text{tgt}}_j$；
     - **全局 $\operatorname{Sim}(3)$ 严格恢复**：无论轨迹离原点多远，无原点杠杆下垂；
     - **相机射线严格不变**：变换后 3D 点在对应新相机下的归一化投影 $(X/Z, Y/Z)$ 与原局部几何完全一致（误差 $< 10^{-9}$）。

---

### 创新 4：双锚持久化 3D 点追踪与稀疏优先 GPU 3D 提升
- **代码落点**：
  - [`asymstream_pi4/pipelines/baselines.py`](../asymstream_pi4/pipelines/baselines.py)（`_sample_and_lift_sparse_tracks_gpu`）
  - [`asymstream_pi4/pipelines/streaming_pipeline.py`](../asymstream_pi4/pipelines/streaming_pipeline.py)（Dual-Anchor Fusion, Multi-Template Memory, Z-Buffer Reranking）
- **核心结构**：
  1. **Origin + Refresh 双锚融合与防漂移校验**：每条查询维护不可覆盖的 `Origin` 锚点与自适应推进的 `Refresh` 锚点；引入 **DINOv3 多模板外观库（`M8`）** 与 **Z-Buffer 表面一致性重排（`M7`）**，仅当刷新分支在外观与物理深度表面上均可靠时接管，大幅降低转身与长遮挡后的漂移。
  2. **稀疏优先 GPU 3D 提升**：取代原版 $\pi^4$ 对全分辨率 $[T, H, W, 3]$ 稠密像素全部做 3D 提升的做法，先在 GPU 上对稀疏 $N_q$ 条查询做双线性采样再提升到世界系并应用 $\operatorname{Sim}(3)$，配合 $t \ge t_q$ 裁剪与块内 `refresh_track_cache` 去重，在 RTX 3090 上使 TAPVid-3D 端到端速度提升约 `2×`。

---

### 创新 5：Tier-2 跨块 $O(1)$ 显存流式双态精修网络（SSM / GatedDeltaNet + 3D N2N + Z-Buffer）
- **代码落点**：
  - [`asymstream_pi4/models/ssm_refiner.py`](../asymstream_pi4/models/ssm_refiner.py)（`SelectiveDiagonalSSMBlock`, `GatedDeltaNetBlock`, `Spatial3DNeighborhoodCoupler`, `CrossChunkDualStateSSMRefiner`, `Tier2RefinerLoss`）
  - [`asymstream_pi4/datasets/cached_tracks.py`](../asymstream_pi4/datasets/cached_tracks.py)（`CachedTier2TrackDataset`）
  - [`scripts/cache_tier2_features.py`](../scripts/cache_tier2_features.py) & [`scripts/train_tier2_refiner.py`](../scripts/train_tier2_refiner.py)
- **核心结构**：
  1. **12 维物理与外观状态表征**：逐点逐帧拼接相对起点位移 $\Delta p_{\text{rel}} \in \mathbb{R}^3$、物理 **3D Z-Buffer 遮挡残差** $\Delta z = z_{\text{cam}}(p_{\text{track}}) - D_{\text{recon}}(u, v)$、追踪置信度、几何置信度、源/刷新 DINOv3 外观余弦、**真实动态窗口接缝标记 `seam_flags`** 以及双锚位置差 $p_{\text{ref}} - p_{\text{raw}} \in \mathbb{R}^3$。
  2. **双支路递推时间骨干 + 3D N2N 空间耦合**：
     - 轨迹支路与可见性支路解耦递推，支持两种 $O(1)$ 状态算子切换：
       - **Selective Diagonal SSM（`row6 / row6d`）**：无除法 Kogge-Stone $O(\log T)$ 并行结合扫描（`parallel_associative_scan`）；
       - **GatedDeltaNet（`row6b / row6c`）**：门控 Delta 关联记忆 $S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$，采用精确 **Chunkwise Parallel WY** 三角求解（`chunk_size=32`，训练提速 `14×`）+ 相机系径向缩放/世界系残差解耦（`ego_logz_head`）。
     - 每层插入 **`Spatial3DNeighborhoodCoupler`**（3D $k$-NN 局部跨轨迹注意力 + 全局 Virtual-Track 瓶颈），让被遮挡点借用邻近可见刚体/铰接点的 3D 运动。
  3. **严格 $O(1)$ 显存分块流式推理（`forward_streaming`）**：
     - `SelectiveDiagonalSSMBlock` 与 `GatedDeltaNetBlock` 均实现 `forward_chunk`，沿时间维按 `chunk_size=256` 逐块从 CPU 送入 GPU，仅跨块传递微小的卷积缓冲与递推隐状态；
     - 在真实已训权重下与整段前向精度误差 `< 1.1e-6`，将 4,325 帧超长序列上的 Tier-2 峰值显存从 `13.6 GiB` 压回恒定 `~4.6 GiB`。
  4. **清晰帧保护门控 + 物理 Z-Buffer 与认知不确定度可见性融合**：
     - 位置残差采用清晰的置信度保护门控 $g_{\text{eff}} = g_{\text{res}} \cdot (1 - 0.75 \cdot c_{\text{clear}})$ 防止清晰帧过修；
     - 推理时将校准良好的 Tier-1 可见性先验 $L_1 = \operatorname{logit}(p_1)$ 与 Tier-2 的 Z-Buffer 可见性 $L_2$ 在 logit 空间融合：
       $$w_2 = \operatorname{clip}\!\Big(0.15 + 0.35\cdot 4p_1(1-p_1) + 0.35\cdot \sigma\!\Big(\frac{\Delta z - 2.5\tau}{0.75\tau}\Big) + 0.15\cdot s_{\text{seam}},\; 0,\; 0.75\Big)$$
       $$L_{\text{fused}} = (1 - w_2) L_1 + w_2 L_2$$
       既在长遮挡后重现（视角/光照变化导致 `dino_cos` 下降）时完整保住 Tier-1 的高重现可见性，又在点真正落到前景深度后方（$\Delta z \gg \tau$）时发挥物理 Z-Buffer 遮挡判别力。
  5. **多域尺度对齐联合训练**：支持 6 域缓存训练（`PointOdyssey train` + `Stereo4D` + `Dynamic Replica` 有监督 + `TUM/Bonn/Sintel` 锚点一致与 Z-Buffer 自监督，严格隔离 `val/test/TAPVid-3D`）；引入逐序列尺度对齐（`align_gt_scale=True`）、深度归一化 Huber 损失与 Periodic-Roll 长遮挡合成增强。

---

### 创新 6：双口径官方评测与严格可复现体系
- **代码落点**：
  - [`asymstream_pi4/evaluation/tracking_metrics.py`](../asymstream_pi4/evaluation/tracking_metrics.py)（`compute_tapvid3d_official_metrics`, `compute_tapvid3d_metrics`, `compute_post_long_occlusion_metrics`, `compute_ajrd_metrics`, `world_to_camera_tracks`）
  - [`scripts/run_eval.py`](../scripts/run_eval.py)（`load_tier2_refiner_strict`, `compute_run_provenance`）
  - [`experiments_benchmark/run_full_benchmark.py`](../experiments_benchmark/run_full_benchmark.py) & [`matched_baseline_adapters.py`](../experiments_benchmark/matched_baseline_adapters.py)
- **核心保障**：
  - 内置与 DeepMind `tapnet/tapvid3d` 公式逐行一致的焦距自适应官方评分器，并列报告全时段（`official_*`）与在线查询后（`official_post_query_*`）两套口径；
  - 启用 Tier-2 时强制校验权重文件存在（拒绝静默回退到随机初始化），结果 JSON 自动记录 `config_sha256` 与 `tier2_checkpoint_sha256`；
  - B200 评测入口直接支持 `asymstream-tier1`、`asymstream-row5g`、`asymstream-row6d` 与自定义 `--config / --tier2-checkpoint`。

---

## 4. 完整消融矩阵与配置文件索引（Row 0 – Row 6d）

| 消融编号 | 配置文件 | 核心启用机制 | 定位 |
| :--- | :--- | :--- | :--- |
| **Row 0** | [`row0_full_joint.yaml`](../configs/ablations/row0_full_joint.yaml) | 原版 $\pi^4$ 全帧联合前向 | 离线显存墙 / B200 上界对照 |
| **Row 1** | [`row1_stride.yaml`](../configs/ablations/row1_stride.yaml) | 离线均匀抽帧（$\le 120$ 帧）+ 位姿插值 | 离线稀疏抽帧对照 |
| **Row 2** | [`row2_naive_chunk.yaml`](../configs/ablations/row2_naive_chunk.yaml) | 朴素滑窗 + 全像素 $\operatorname{Sim}(3)$ | 最弱流式基线 |
| **Row 3** | [`row3_masked_sim3.yaml`](../configs/ablations/row3_masked_sim3.yaml) | + 动态掩码双锚 Huber-IRLS $\operatorname{Sim}(3)$ | 验证动态掩码拼接收益 |
| **Row 4** | [`row4_hybrid_window.yaml`](../configs/ablations/row4_hybrid_window.yaml) | + 有界混合窗 $M_{\text{stat}} \cup M_{\text{dyn}}$ | 验证混合锚点窗收益 |
| **Row 5** | [`row5_asymstream_tier1.yaml`](../configs/ablations/row5_asymstream_tier1.yaml) | + 非对称双分支 KV 路由 + PAGE-4D 软抑制 + 双锚追踪 | **Tier-1 基础版** |
| **Row 5b** | [`row5b_asymstream_gcr.yaml`](../configs/ablations/row5b_asymstream_gcr.yaml) | + 点云拟合版双向 GCR（`max_keyframes=24`） | GCR v1 消融 |
| **Row 5c** | [`row5c_asymstream_gcr_trajbank.yaml`](../configs/ablations/row5c_asymstream_gcr_trajbank.yaml) | + `StaticTrajectoryBank` 高层注入 | 轨迹记忆库消融 |
| **Row 5d** | [`row5d_asymstream_wave1_gcr_2pass.yaml`](../configs/ablations/row5d_asymstream_wave1_gcr_2pass.yaml) | + 高动态两阶段几何重跑 + Camera Register Pool + Surprise 触发 | Wave 1 组合消融 |
| **Row 5e** | [`row5e_asymstream_wave2_salad_fast.yaml`](../configs/ablations/row5e_asymstream_wave2_salad_fast.yaml) | + SALAD 根尺度锚定 + 三联回环 + FastVGGT 保护合并 | Wave 2 组合消融 |
| **Row 5f** | [`row5f_asymstream_wave3_trackon2.yaml`](../configs/ablations/row5f_asymstream_wave3_trackon2.yaml) | + DINOv3 多模板外观库 + Z-Buffer 候选重排 | Wave 3 追踪消融 |
| **Row 5g** | [`row5g_asymstream_pose_gcr.yaml`](../configs/ablations/row5g_asymstream_pose_gcr.yaml) | **Pose-Anchored GCR（60 帧质量分桶 + 几何验收 + 低视差保尺度）+ 逆深度 & 姿态三脚架重叠 $\operatorname{Sim}(3)$ + 单块直通** | **Tier-1 最终加强版** |
| **Row 6** | [`row6_asymstream_tier2.yaml`](../configs/ablations/row6_asymstream_tier2.yaml) | Row 5 + Tier-2 Selective SSM + 3D N2N（$O(1)$ 分块流式 + 可见性融合） | Tier-2 SSM 独立消融 |
| **Row 6b** | [`row6b_asymstream_tier2_deltanet.yaml`](../configs/ablations/row6b_asymstream_tier2_deltanet.yaml) | Row 5 + Tier-2 Chunkwise WY GatedDeltaNet + Ego/Allo 解耦 | Tier-2 DeltaNet 消融 |
| **Row 6c** | [`row6c_asymstream_best_tier1_deltanet.yaml`](../configs/ablations/row6c_asymstream_best_tier1_deltanet.yaml) | Row 5d + Tier-2 GatedDeltaNet | Wave 1 + DeltaNet 组合 |
| **Row 6d** | [`row6d_asymstream_gcr_ssm.yaml`](../configs/ablations/row6d_asymstream_gcr_ssm.yaml) | **Row 5g（Pose-Anchored GCR + Clean $\operatorname{Sim}(3)$）+ Tier-2 $O(1)$ Streaming SSM Refiner** | **旗舰完整版（Full System）** |

---

## 5. 复杂度与显存特征汇总

| 模块 | 显存复杂度（随视频帧数 $T$） | 可训练参数量 | 说明 |
| :--- | :---: | :---: | :--- |
| 冻结 $\pi^4$ 底座 + 混合窗推理 | **$O(1)$**（$|V_k| \le 64$，`~4.5–5.1 GiB`） | `0`（完全冻结） | DINOv3 / MotionMask 均采用有界 LRU 缓存 |
| Pose-Anchored Bidirectional GCR | **$O(1)$**（$|R| \le 60$，`~5.5 GiB`） | `0` | 仅在周期/回环/末尾触发，开销极小 |
| Tier-2 Streaming Dual-State Refiner | **$O(1)$**（`chunk_size=256`，`< 60 MiB` 额外显存） | `~5M`（SSM `5.5 MB` / DeltaNet `4.6 MB`） | 逐块传递 `(conv_buf, ssm_state / S_mat)`，与全序列误差 `< 1.1e-6` |
