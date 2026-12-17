---
name: colab-parallel-auxiliary
description: "User's rule for compute: local 3090 Ti is the main machine, Colab is the auxiliary for parallel runs on the most cost-effective GPU; units are precious (2026-12-17): spend them only on computation the result needs, never on throwaway work or idle sessions"
metadata:
  node_type: memory
  type: feedback
  originSessionId: ea34519e-07c9-44c2-9789-16e94ae8da8c
  modified: 2026-11-22T10:53:35.259Z
---

When the Colab account has compute units, use them without asking: run extra experiments in parallel on the GPU type with the best cost-effectiveness, and do not hold back a reserve. The local RTX 3090 Ti stays the main machine; Colab only assists it. The user also asked for the measurements to be written down for later use.

**Why:** said during DL Lab 6 on 2026-11-22 ("如果有計算單元的話，你就直接用性價比最高的平行訓練，不用留剩餘的額度"; "簡單來說就是以3090為主 其他的就是輔助你"). The user was weighing whether 1,000 units a month would cover the course labs and wants units turned into results, not saved; in Lab 4 the budget ran short and the GPU had been chosen without measuring.

**How to apply:** keep the main line of work (the runs the final recipe depends on, final notebook runs) on the 3090 Ti; send independent side experiments to Colab, one session per run. Choose the GPU from [[colab-gpu-cost-effectiveness]] or re-measure. The full list of machines and the standing permission to use them in later tasks is in [[compute-resources-never-idle]]. Still stop every session the moment its run ends, and report the balance when it changes much. This does not lift other standing rules of a lab (no Kaggle submission, no commit without the user's word).

**Update 2026-12-17 (DL final project):** the user topped the account up to about 600 units and said "有需要你可以跟我要 unit 但是要值得", "可以加速一下必要的計算", then "Colab 資源很珍貴，不要浪費時間在沒意義的事情上面". This narrows the 2026-11-22 "do not hold back a reserve": units may still be used without asking, but only on computation the deliverable needs.

**How to apply (my interpretation of "沒意義的事"):** no throwaway benchmark runs (read the speed from the first 500 steps of a real run instead); debug the driver on a CPU session (0.08 units/h) so a GPU session goes from creation to the first training step by script, with no agent thinking or manual stepping while it is up; do not open sessions only to compare GPU types; do not send to Colab what a free GPU that is idle anyway could finish in time; when asking for more units, say which runs they pay for and how many each.

Later the same day the user added "必要的花費可以 你自己判斷有沒有有效地運用？": necessary spending needs no approval, and judging whether the units are used effectively is my job. Decide alone, then report what was spent and what it bought; do not ask the user to choose between local and Colab for a given run.
