---
name: colab-parallel-auxiliary
description: "User's rule for compute (2026-11-22): local 3090 Ti is the main machine, Colab is the auxiliary for parallel runs on the most cost-effective GPU, and the compute-unit balance need not be saved"
metadata:
  node_type: memory
  type: feedback
  originSessionId: ea34519e-07c9-44c2-9789-16e94ae8da8c
  modified: 2026-11-22T10:53:35.259Z
---

When the Colab account has compute units, use them without asking: run extra experiments in parallel on the GPU type with the best cost-effectiveness, and do not hold back a reserve. The local RTX 3090 Ti stays the main machine; Colab only assists it. The user also asked for the measurements to be written down for later use.

**Why:** said during DL Lab 6 on 2026-11-22 ("如果有計算單元的話，你就直接用性價比最高的平行訓練，不用留剩餘的額度"; "簡單來說就是以3090為主 其他的就是輔助你"). The user was weighing whether 1,000 units a month would cover the course labs and wants units turned into results, not saved; in Lab 4 the budget ran short and the GPU had been chosen without measuring.

**How to apply:** keep the main line of work (the runs the final recipe depends on, final notebook runs) on the 3090 Ti; send independent side experiments to Colab, one session per run. Choose the GPU from [[colab-gpu-cost-effectiveness]] or re-measure. The full list of machines and the standing permission to use them in later tasks is in [[compute-resources-never-idle]]. Still stop every session the moment its run ends, and report the balance when it changes much. This does not lift other standing rules of a lab (no Kaggle submission, no commit without the user's word).
