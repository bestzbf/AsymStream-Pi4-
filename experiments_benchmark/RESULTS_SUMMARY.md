# Verified RTX 3090 (24 GB) Experimental Results Snapshot

All results below were executed directly on a single **NVIDIA RTX 3090 (24 GB)** using frozen `checkpoints/pi4/model.safetensors` weights and canonical evaluation protocols.

---

## 1. PointOdyssey `test` (Full 13 Sequences, $T = 1,149\text{--}4,325$ frames, mean $2,292.23$ frames, total $29,799$ frames)

| Method | OOM Rate ↓ | Peak VRAM (GiB) ↓ | FPS ↑ | ATE RMSE ↓ | AbsRel ↓ | $\delta < 1.25$ ↑ | AJ\_3D ↑ | APD\_3D ↑ | MTE\_3D ↓ | MTE\_2D ↓ | Survival\_2D ↑ | AJ\_3D\_reapp ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `row0_full_joint` (orig. $\pi^4$) | **1.0000 (13/13 OOM)** | - | - | - | - | - | - | - | - | - | - | - |
| `row1_stride` (offline 120f + interp) | 0.0000 | 6.0386 | - | **0.0388** | 0.1404 | 0.9176 | 0.4858 | 0.7386 | 0.2760 | 12.2470 | 0.4653 | 0.6075 |
| `row2_naive_chunk` ($W=48$) | 0.0000 | **4.1294** | **3.2447** | 0.2558 | 0.0795 | 0.9334 | 0.2248 | 0.4346 | 1.2160 | 66.9193 | 0.3346 | 0.2797 |
| `row3_masked_sim3` | 0.0000 | 4.4190 | 3.0401 | 0.1498 | 0.0625 | 0.9607 | **0.5121** | 0.7713 | 0.2921 | **6.7498** | **0.6972** | 0.6909 |
| `row4_hybrid_window` | 0.0000 | 4.5777 | 2.4559 | 0.1440 | **0.0614** | **0.9613** | 0.5105 | **0.7740** | **0.2916** | 7.6990 | 0.6861 | 0.6886 |
| `row5_asymstream_tier1` | 0.0000 | 4.5777 | 2.4181 | 0.1495 | 0.0637 | 0.9588 | 0.5094 | 0.7733 | 0.2917 | 7.7277 | 0.6861 | **0.6891** |

Key takeaways:
- Original $\pi^4$ (`row0_full_joint`) OOMs on **13/13** `PointOdyssey test` sequences on RTX 3090 24 GB (**high-VRAM server needed to measure its true $T > 1,000$ VRAM/compute ceiling!**).
- `AsymStream` runs up to **4,325 frames** at **constant $\le 4.58\text{ GiB}$ VRAM**, improving `AJ_3D` by **$2.27\times$**, reducing `MTE_2D` by **$-88.5\%$**, and outperforming even the offline 120-frame upper bound `row1_stride` on `AbsRel`, `AJ_3D`, `APD_3D`, `MTE_2D`, and `AJ_3D_reapp`.

---

## 2. TUM RGB-D Dynamics (`test`, 4 Full Real Sequences, mean $892.75$ frames)

| Method | OOM Rate ↓ | Peak VRAM (GiB) ↓ | FPS ↑ | ATE RMSE ↓ | RPE Trans ↓ | AbsRel ↓ | $\delta < 1.25$ ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `row0_full_joint` | **1.0000** | - | - | - | - | - | - |
| `row1_stride` (offline 120f) | 0.0000 | 7.3591 | - | **0.0170** | **0.0022** | 0.0953 | 0.9226 |
| `row2_naive_chunk` | 0.0000 | **4.4897** | **4.3391** | 0.1540 | 0.0150 | 0.1131 | 0.8931 |
| `row3_masked_sim3` | 0.0000 | 5.0965 | 3.2180 | 0.0654 | 0.0122 | 0.0674 | 0.9514 |
| **`row5_asymstream_tier1`** | 0.0000 | 5.0972 | 3.1300 | **0.0600** | 0.0116 | **0.0667** | 0.9515 |
| `row5b_asymstream_gcr` | 0.0000 | 5.0989 | 2.7833 | 0.0807 | **0.0102** | 0.0712 | 0.9420 |
| `row5e_asymstream_wave2_salad_fast` | 0.0000 | 5.7576 | 2.1493 | 0.0718 | 0.0121 | 0.0679 | **0.9521** |
| `row5f_asymstream_wave3_trackon2` | 0.0000 | 5.7576 | 2.1570 | 0.0734 | 0.0122 | 0.0676 | 0.9518 |

---

## 3. Bonn RGB-D Dynamic (`test`, All 8 Full Real Sequences, mean $688.5$ frames)

| Method | Peak VRAM (GiB) ↓ | FPS ↑ | ATE RMSE ↓ | RPE Trans ↓ | AbsRel ↓ | $\delta < 1.25$ ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `row2_naive_chunk` | **4.4897** | **4.5593** | 0.1942 | 0.0268 | 0.1127 | 0.8572 |
| `row3_masked_sim3` | 5.0965 | 3.3723 | 0.1599 | 0.0239 | **0.0803** | 0.9272 |
| `row5_asymstream_tier1` | 5.0988 | 3.2757 | 0.1660 | 0.0255 | 0.0808 | **0.9289** |
| `row5b_asymstream_gcr` | 5.0989 | 2.9437 | 0.1578 | 0.0227 | 0.0818 | 0.9271 |
| **`row5d_asymstream_wave1_gcr_2pass`** | 5.4301 | 2.5673 | **0.1561** | 0.0222 | 0.0819 | 0.9280 |
| `row5e_asymstream_wave2_salad_fast` | 5.7574 | 2.5642 | 0.1576 | **0.0214** | 0.0836 | 0.9271 |
| `row5f_asymstream_wave3_trackon2` | 5.7571 | 2.5691 | 0.1573 | 0.0220 | 0.0828 | 0.9267 |

---

## 4. PointOdyssey `sample` (256 frames, Phase-1 Wave 1–3 Tier-1 Shootout)

| Method | ATE RMSE ↓ | AbsRel ↓ | AJ\_3D ↑ | APD\_3D ↑ | MTE\_3D ↓ | MTE\_2D ↓ | Survival\_3D ↑ | AJ\_3D\_reapp ↑ | APD\_3D\_reapp ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `row2_naive_chunk` | 0.0867 | 0.0486 | 0.4696 | 0.7944 | 0.1365 | 6.0334 | 0.6728 | 0.4878 | 0.5307 |
| `row5_asymstream_tier1` | **0.0672** | **0.0375** | 0.5705 | 0.8755 | 0.1056 | 3.7846 | 0.7079 | 0.4964 | 0.7756 |
| `row5b_asymstream_gcr` | 0.0797 | 0.0381 | 0.5746 | 0.8832 | 0.0972 | 3.7846 | 0.7048 | 0.5023 | 0.7856 |
| `row5c_asymstream_gcr_trajbank` | 0.0793 | 0.0380 | **0.5761** | 0.8839 | 0.0972 | 3.8017 | 0.7077 | **0.5055** | 0.7864 |
| `row5d_asymstream_wave1_gcr_2pass` | 0.0763 | 0.0378 | 0.5756 | 0.8834 | **0.0971** | 3.7875 | 0.7099 | 0.5012 | 0.7859 |
| `row5f_asymstream_wave3_trackon2` | 0.0813 | 0.0385 | 0.5752 | **0.8860** | 0.1027 | 3.7700 | **0.7230** | 0.4696 | **0.8051** |

- **Phase-1 Composite Winner** (`results/best_tier1_config.txt`): **`row5d_asymstream_wave1_gcr_2pass.yaml`**
- **Pending Automatic Runs on RTX 3090**: `row5d` on full `PointOdyssey test`, multi-domain Tier-2 (`row6` SSM + `row6b` GatedDeltaNet + `row6c` winner+DeltaNet) across `PointOdyssey test`, `TAPVid-3D PStudio` (156 seqs), and `MPI-Sintel`.

The matched B200 geometry tables report full-scene Row 5h and Row 5g comparisons and the two Stable3R memory modes. [B200 geometry results](results/b200_row5h_stable3r_20261202/README.md)
