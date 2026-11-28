# Tier‑1 单卡跟踪性能诊断

B200 第 2 张卡跑 ADT 时采了 26 个样本。SM 利用率中位数 15.5%，平均功耗 225 W，功耗上限 1000 W。采样时核心维持 1965 MHz，显存使用 9.2 GiB，未触发功耗和温度降频。25 秒内评估进程的物理读盘字节和读取调用数均无增长。PStudio 两段的加载和解码约 1.0–1.2 秒，ADT 约 2.5 秒。 [性能原始数值](tracking_performance.json)

PStudio 两段的 150 帧分别有 114 和 117 个查询起始帧。按 Tier‑1 的窗口调度，仅原始锚点就约需 307 和 327 次跟踪头调用，刷新锚点还会增加调用。上游 Pi4 的跟踪头对每次调用执行五轮细化，每轮按小批同步搬运特征、隐状态和光流。保留这些窗口张量在 GPU 上，可继续使用同一组权重、算子、窗口及查询。

| 单卡 B200 对照 | 旧版 | 显存常驻 | 提速 |
| --- | ---: | ---: | ---: |
| PStudio 尺寸，单次跟踪头 | 5.611 s | 0.525 s | 10.70× |
| ADT 尺寸，单次跟踪头 | 11.170 s | 1.105 s | 10.11× |
| PStudio 真实 56 帧片段，端到端 | 55.97 s | 24.04 s | 2.33× |
| 同一真实片段的 PyTorch 峰值显存 | 3.57 GiB | 4.12 GiB | — |

端到端旧版取两次的中间值。两种输入尺寸的跟踪头测试逐元素一致。固定真实窗口特征的六次跟踪头对照也逐元素一致。端到端的 2D 轨迹、可见性和置信度一致，AJ‑3D、APD‑3D、OA 在旧版两次及显存常驻版中相同。最大深度差为 0.074，旧版两次重跑的最大差为 0.095。测速只用于验证运行时，片段成绩独立于正式评估。 [对照数值](tracking_performance.json)

## 复现

在单独的 Pi4 源码 checkout 中应用补丁，随后在全量运行命令里加入 `--pi4-source "$PI4_SOURCE" --tracker-window-on-gpu`。该选项适用于 Tier‑1。 [Pi4 跟踪缓冲区补丁](../../compat/pi4_tracking_device_buffers.patch)

```bash
git -C "$PI4_SOURCE" apply --unidiff-zero "$PWD/experiments_benchmark/compat/pi4_tracking_device_buffers.patch"
```
