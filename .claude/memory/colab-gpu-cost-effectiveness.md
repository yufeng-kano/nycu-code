---
name: colab-gpu-cost-effectiveness
description: "Measured Colab GPU speed and compute-unit burn (2026-11-22), which GPU to rent for which model, batch-size findings, and the colab CLI pitfalls"
metadata:
  node_type: memory
  type: reference
  originSessionId: ea34519e-07c9-44c2-9789-16e94ae8da8c
  modified: 2026-11-22T11:15:04.257Z
---

Measured 2026-11-22 with `deep-learning/lab-6/scripts/tools/bench_gpu.py` (synthetic inputs on the GPU, mixed precision, training step incl. backward; GPU side only, no data loading). Raw logs: `deep-learning/lab-6/logs/colab-bench-*.log`.

| GPU | units / h | wide U-Net 64 px, 72.6M (batch 128) | DiT width 384 depth 12, 256 tokens (batch 128) | Lab 4 mini-SAM 320 px, 35.5M (batch 16) |
|---|---|---|---|---|
| L4 (22 GB) | 1.94 | 134 img/s | 337 img/s | 80 img/s |
| A100 (40 GB) | 6.73 | 607 img/s | 1,419 img/s | 216 img/s (282 at batch 128) |
| GB10 (`nycu-gb10-c`) | 0 | 143 img/s | 322 img/s | 70 img/s |
| local RTX 3090 Ti | 0 | about 302 img/s (real training) | not measured alone | 110 img/s (real training, 17.1M model) |

Images per compute unit: U-Net L4 249k / A100 325k; DiT L4 626k / A100 759k; mini-SAM L4 148k / A100 115k (135k at batch 32). So A100 for the Lab 6 diffusion models (4.5 x faster than L4 and 20 to 30% cheaper per image, about 2 x the 3090 Ti), L4 for the mini-SAM-like model when time does not matter. G4 (RTX PRO 6000 Blackwell, 96 GB) burned 8.9 to 10 units/h in Lab 4 (459 img/s on mini-SAM with real data loading) but returned "Service Unavailable" on 2026-11-22; H100 is refused for this account (no quota or entitlement); a second A100 session was granted only after about nine minutes of retries (same "Service Unavailable"), so keep retrying; T4 was not measured. Rates drift, so re-read `colab usage` while a session runs.

Findings that answer "was the GPU badly used at small batch / low VRAM":

- Billing is by time only. Throughput is what matters, not VRAM fill.
- Batch size barely changes throughput once GPU utilisation is near 100%, which it already is at batch 32: A100 U-Net 487 / 558 / 607 / 637 img/s at batch 32 / 64 / 128 / 256 (VRAM 4.5 / 7.7 / 14 / 27 GB); L4 is flat from batch 32.
- Two trainings on one GPU are slower in total than one alone (A100 U-Net 536 vs 607 img/s; DiT 1,252 vs 1,419). Do not pack runs into one session; open one session per run.
- So low VRAM use in Lab 4 was not the waste. The levers are GPU choice (measure img/s per unit first), not running experiments that do not change the final recipe, and stopping sessions at once.

**How to apply:** before a Colab training campaign, spend about 8 minutes and 1 unit per GPU type on `bench_gpu.py` with the real model, pick the best images-per-unit (or the fastest if the deadline is near), record it here. The local 3090 Ti stays the main machine; Colab is the auxiliary for parallel runs, see [[colab-parallel-auxiliary]].

colab CLI (`~/.local/bin/colab`, 0.7.5) pitfalls met on 2026-11-22, on top of the ones in `deep-learning/lab-4/CLAUDE.md`:

- `colab new` can fail with "Service Unavailable" for a GPU type (no units charged); retry later or take another type. The same error is what a third concurrent session gets: the account is limited to two sessions.
- The first `colab exec` after `colab new` often dies with "Connection was lost"; retry it. Check every step's output, because a failed mkdir silently breaks the uploads after it.
- `colab upload` of one 80 MB file failed with HTTP 500. Split into 40 MB chunks, retry each, `cat` them on the VM and compare md5; clear the chunk folder first so that stale chunks of an earlier attempt are not concatenated in.
- A session keeps burning units when the local driver script exits early; always check `colab sessions` / `colab usage` after a failure.
- The VM has torch 2.14 (local 2.9.1), so recompute any reported metric locally on the downloaded outputs.
- Driver scripts of that day (session scratchpad, not kept): create session, chunked upload of a code + data tarball and a checkpoint, start the run detached with `subprocess.Popen(start_new_session=True)`, mirror the log every 5 min and the checkpoint every 30, download results, stop the session.
