# Lab 6 runs

## Where things stand (2026-11-19)

| version | recipe | gFID |
|---|---|---|
| U-Net, pixels (fallback) | TA template, 51,200 updates at batch 32, DDIM 100 steps | 32.40 |
| DiT, pixels (fallback) | TA template, same budget and sampler | 97.80 |
| DiT, RAE, template budget | encoder 001 + bottleneck to 32 channels and decoder 018, run 019 (REPA, batch 32), 100 steps with eta 1 and guidance 1.0 | 51.15 (60.96 with the template's sampler) |
| DiT, RAE, best | the same with batch 256 (run 023), 100 steps with eta 1 and guidance 1.0; images in `result/023-latent-dit-repa-c32-b256.zip` | 39.96 (51.18 with the template's sampler) |
| U-Net, RAE, best | U-Net on the same latent, run 022 (no REPA, batch 32), 100 steps with eta 1 | 77.61 (80.84 with the template's sampler) |

The RAE DiT beats the pixel DiT at the same budget (51.15 or 60.96 against 97.80) but no RAE model beats the pixel U-Net (32.40). Nothing has been submitted to Kaggle, so every number is the local FID.

FID is the local one (`scripts/tools/fid.py`: pytorch-fid Inception weights, all 8,189 real images as reference). Lower is better.

Reference points of the local FID (2026-11-19): real set against itself 0.00; two random halves of the real set against each other 8.23 (seeds 0-2: 8.22 / 8.26 / 8.21); a random half against the whole set 2.17. A finite sample alone costs several points, so a generator that matched the data perfectly would still score about 4 with 8,189 samples (estimate from the halves). Reconstructions (rFID) are paired with the real images and can go below that.

## Pixel-space baselines (the fallback)

| run | backbone | change vs previous | params | updates | batch | lr | time | sampler / steps / seed | gFID | Kaggle public |
|---|---|---|---|---|---|---|---|---|---|---|
| notebook-baseline-unet | U-Net, pixels | TA template as shipped, 200 epochs | 18.2M | 51,183 | 32 | 1e-4 | 44.2 min training, 7.2 min sampling | DDIM / 100 / 12345, EMA | 32.40 | - |
| notebook-baseline-dit | DiT, pixels | TA template as shipped, 200 epochs | 9.8M | 51,182 | 32 | 1e-4 | 20.5 min training, 2.7 min sampling | DDIM / 100 / 12345, EMA | 97.80 | - |

Sampler on the fallback U-Net weights (no retraining, `scripts/tools/sample_pixel.py`, seed 12345, 8,189 images at batch 512; the notebook's own export at batch 32 scored 32.40 with the first setting):

| sampler | steps | eta | gFID | sampling time |
|---|---|---|---|---|
| DDIM | 100 | 0 | 32.63 | about 6 min |
| DDIM | 100 | 1 | 25.45 | about 6 min |
| DDIM | 250 | 1 | 23.21 | 15 min |

Fresh noise at every step (eta 1) is worth 7 points and more steps help further, as in the latent models. DDPM with all 1,000 steps (about 1 h per 8,189 images) is left for the final candidates.

The same sweep on the fallback DiT weights: DDIM 100 steps eta 0 / eta 1 = 98.19 / 88.11, 250 steps eta 1 = 92.35. Fresh noise helps the pixel DiT too, but it stays far behind the RAE DiT (39.96).

## Pixel-space iteration (phase P4b, from 2026-11-19)

Direction from the user on 2026-11-19: iterate towards the best Kaggle score; the RAE is no longer mandatory. Public leaderboard at 18:39 UTC: 12.95, 13.44, 14.80, TA baseline 87.36. Unless stated, gFID here is DDIM 100 steps at eta 1, seed 12345, EMA weights, where the fallback U-Net scores 25.45.

| run | backbone | change vs previous | params | updates | batch | lr | time | gFID (DDIM 100, eta 1) | other samplers |
|---|---|---|---|---|---|---|---|---|---|
| notebook-baseline-unet | U-Net (64, (1, 2, 4, 4)) | TA template | 18.2M | 51,183 | 32 | 1e-4 | 44.2 min | 25.45 | 32.63 at eta 0; 23.21 with 250 steps |
| 027-pixel-unet-b128 | U-Net (64, (1, 2, 4, 4)) | batch 128 instead of 32 (four times the images) | 18.2M | 51,200 | 128 | 1e-4 | 176.8 min (includes four evaluations and a shared GPU for part of it) | 18.42 | 15.99 with 250 steps (images in `result/027-pixel-unet-b128.zip`); at 12,800 / 25,600 / 38,400 updates: 32.30 / 23.55 / 20.16 |
| 028-pixel-unet-w128 | U-Net (128, (1, 2, 4, 4)) | 027 with base width 128 instead of 64 | 72.6M | 51,200 | 128 | 1e-4 | 440.3 min (includes four evaluations of 16 min) | 15.01 | 12.17 with 250 steps (images in `result/028-pixel-unet-w128.zip`); 11.54 with DDPM 1,000 steps (`result/028-pixel-unet-w128-ddpm1000.zip`, 314 min on a shared GPU, about 160 min alone); at 12,800 / 25,600 / 38,400 updates: 22.53 / 17.36 / 15.61 |
| 029-pixel-unet-b128-long (stopped at 78,400) | U-Net (64, (1, 2, 4, 4)) | 027 continued from its checkpoint towards 102,400 updates | 18.2M | 76,800 of 102,400 | 128 | 1e-4 | stopped by hand: the curve had gone flat | 17.75 at 76,800 | 17.92 at 64,000 (027 at 51,200: 18.42) |
| 030-pixel-dit-b128 | DiT (patch 4, width 256, depth 8) | TA template DiT with batch 128 instead of 32 (fallback DiT weights: 88.11) | 9.8M | 51,200 | 128 | 1e-4 | 143.6 min (shared GPU) | 70.02 | at 12,800 / 25,600 / 38,400 updates: 153.11 / 97.18 / 79.76 |
| 031-pixel-dit-b128-xpred | DiT (patch 4, width 256, depth 8) | 030 with a network that outputs the clean image, converted to noise inside the model (loss still the noise MSE) | 9.8M | 51,200 | 128 | 1e-4 | 139.8 min (shared GPU) | 82.07 | at 12,800 / 25,600 / 38,400 updates: 175.58 / 129.17 / 99.43; worse than 030 at every point |
| 032-pixel-dit-b128-vpred | DiT (patch 4, width 256, depth 8) | 030 with a network that outputs the velocity, converted to noise inside the model (loss still the noise MSE) | 9.8M | 51,200 | 128 | 1e-4 | 139.4 min (shared GPU) | 67.28 | at 12,800 / 25,600 / 38,400 updates: 148.25 / 94.70 / 75.73; 3 points better than 030 |
| 033-pixel-unet-b128-drop0 | U-Net (64, (1, 2, 4, 4)) | 027 with dropout 0.0 instead of 0.1 | 18.2M | 51,200 | 128 | 1e-4 | 181.4 min (shared GPU for the first hour) | 15.77 | 15.16 with 250 steps (027: 15.99); at 12,800 / 25,600 / 38,400 updates: 30.75 / 20.85 / 17.55; 027 ended at 18.42 |
| 034-pixel-unet-b128-lr2e4 | U-Net (64, (1, 2, 4, 4)) | 027 with learning rate 2e-4 instead of 1e-4 | 18.2M | 51,200 | 128 | 2e-4 | 163.3 min | 16.95 | 14.28 with 250 steps (027: 15.99); at 12,800 / 25,600 / 38,400 updates: 29.07 / 20.94 / 18.27; 027 ended at 18.42 |
| 035-pixel-unet-w128-drop0-lr2e4 | U-Net (128, (1, 2, 4, 4)) | 028 with dropout 0.0 and learning rate 2e-4 (two changes at once, each tested alone in 033 and 034) | 72.6M | 51,200 | 128 | 2e-4 | 413.5 min | 13.49 | 12.78 with 250 steps, which is worse than 028 with 250 steps (12.17) although the 100-step score is better; at 12,800 / 25,600 / 38,400 updates: 23.24 / 15.50 / 13.69; 028 ended at 15.01 |
| 038-pixel-unet-w128-lr2e4 | U-Net (128, (1, 2, 4, 4)) | 028 with learning rate 2e-4 instead of 1e-4 (dropout stays 0.1) | 72.6M | 51,200 | 128 | 2e-4 | about 7.5 h of training spread over 11 h (shared GPU, one restart from the 25,600 checkpoint after an out-of-memory error) | 13.82 | 11.42 with 250 steps (028: 12.17, 035: 12.78; images in `result/038-pixel-unet-w128-lr2e4.zip`); 10.82 with DDPM 1,000 steps (028: 11.54; `result/038-pixel-unet-w128-lr2e4-ddpm1000.zip`); at 12,800 / 25,600 / 38,400 updates: 22.77 / 16.42 / 14.62; 028 ended at 15.01 |
| 037-pixel-dit-b128-drop0-lr2e4 | DiT (patch 4, width 256, depth 8) | 030 with dropout 0.0 and learning rate 2e-4 | 9.8M | 51,200 | 128 | 2e-4 | 69.0 min | 52.59 | 55.66 with 250 steps: more steps hurt the DiT, as on the fallback DiT weights; at 12,800 / 25,600 / 38,400 updates: 110.74 / 70.42 / 58.93; 030 ended at 70.02 |
| 039-pixel-dit-b128-drop0-lr2e4-long | DiT (patch 4, width 256, depth 8) | 037 continued from its checkpoint to 204,800 updates (four times the length) | 9.8M | 204,800 | 128 | 2e-4 | 448.3 min in total (shared GPU; about 280 min alone) | 28.30 | 50 / 150 / 250 steps at eta 1: 29.68 / 28.02 / 28.99, DDPM 1,000 steps: 30.69 (more steps do not help the DiT); 100 steps at eta 0 / 0.5: 29.27 / 28.76; at 76,800 / 102,400 / 128,000 / 153,600 / 179,200 updates: 44.22 / 39.57 / 35.65 / 32.59 / 30.14; beats the RAE DiT (39.96) from 102,400 updates on |
| 040-pixel-dit-w384d12 | DiT (patch 4, width 384, depth 12, 6 heads) | the recipe of 037 / 039 on a larger DiT | 32.5M | 102,400 | 128 | 2e-4 | 505.6 min (shared GPU for most of it) | 22.91 | 150 / 200 / 250 steps: 21.03 / 20.73 / 20.59 (the 250-step images are in `result/040-pixel-dit-w384d12.zip`), DDPM 1,000 steps: 20.29; at 25,600 / 51,200 / 76,800 updates: 49.24 / 33.67 / 27.15; the template-size DiT needs 204,800 updates for 28.30 |
| 041-pixel-unet-w128-lr2e4-long | U-Net (128, (1, 2, 4, 4)) | 038 continued from its checkpoint toward 102,400 updates (twice the length) | 72.6M | stopped at 84,800 | 128 | 2e-4 | about 6 h on top of 038 | 14.69 at 76,800 updates (038 at 51,200: 13.82) | 250 steps at 76,800 updates: 12.70 (038: 11.42), checkpoint kept as `checkpoints/041-at-76800.pt`. Longer training makes this model worse on both samplers, so the run was stopped and the GPU given to 044. Unsuccessful attempt. |
| 042-pixel-dit-w384d12-long | DiT (patch 4, width 384, depth 12, 6 heads) | 040 continued from its checkpoint to 204,800 updates (twice the length) | 32.5M | 204,800 | 128 | 2e-4 | 187 min on a Colab A100 for the second half (040: 505.6 min on the shared 3090 Ti) | 15.90 | 250 steps: 14.54 (040: 20.59; images in `result/042-pixel-dit-w384d12-long.zip`, format checked, local re-score 14.537); at 128,000 / 153,600 / 179,200 updates: 18.80 / 17.22 / 16.38, still falling |
| 043-pixel-unet-w128-lr2e4-drop02 | U-Net (128, (1, 2, 4, 4)) | 038 with dropout 0.2 instead of 0.1 | 72.6M | 51,200 | 128 | 2e-4 | 218.7 min on a Colab A100 | 15.07 | 250 steps: 11.98 (038: 11.42; local re-score 11.98; `result/043-pixel-unet-w128-lr2e4-drop02.zip`); at 12,800 / 25,600 / 38,400 updates: 23.50 / 18.22 / 16.04 (038: 22.77 / 16.42 / 14.62). More dropout is worse, as no dropout was (035): 0.1 stays. Unsuccessful attempt. |
| 044-pixel-unet-w128-lr2e4-attn16 | U-Net (128, (1, 2, 4, 4)) with self-attention after each residual block at 16 x 16 as well | 038 plus four attention layers at level 2 (encoder and decoder) | 76.8M | 51,200 | 128 | 2e-4 | 464.0 min on the 3090 Ti | 15.53 | 250 steps: 12.47 (038: 11.42; `result/044-pixel-unet-w128-lr2e4-attn16.zip`); at 12,800 / 25,600 / 38,400 updates: 24.15 / 18.41 / 16.53 (038: 22.77 / 16.42 / 14.62). Behind 038 at every point. Unsuccessful attempt. |
| 045-pixel-unet-w192-lr2e4 | U-Net (192, (1, 2, 4, 4)) | 038 with base width 192 instead of 128 (192 / 384 / 768 / 768 channels; 22 GB of GPU memory at batch 128) | 163.4M | 51,200 | 128 | 2e-4 | 383.6 min on a Colab A100 | 12.13 | **250 steps: 10.83** (local 10.826; 038: 11.42; `result/045-pixel-unet-w192-lr2e4.zip`, format checked); at 12,800 / 25,600 / 38,400 updates: 22.81 / 15.48 / 12.70 (038: 22.77 / 16.42 / 14.62). DDPM 1,000 steps: **10.76** (local 10.761; 038: 10.82; `result/045-pixel-unet-w192-lr2e4-ddpm1000.zip`, format checked, 282.7 min on the shared RTX 5070 Ti), so the full chain adds only 0.07 here against 0.60 for 038. Best U-Net so far; EMA weights alone in `checkpoints/045-pixel-unet-w192-lr2e4-ema.pt`. |
| 046-pixel-unet-w128-lr3e4 | U-Net (128, (1, 2, 4, 4)) | 038 with learning rate 3e-4 instead of 2e-4 | 72.6M | 51,200 | 128 | 3e-4 | 930.3 min on the GB10 | 15.46 | 250 steps: 13.37 (038: 11.42, 049: 12.24; `result/046-pixel-unet-w128-lr3e4.zip`); at 12,800 / 25,600 / 38,400 updates: 27.20 / 18.24 / 15.90 (038: 22.77 / 16.42 / 14.62). Behind at every point by more than the seed spread. Unsuccessful attempt. |
| 047-pixel-unet-w128-lr2e4-b64 | U-Net (128, (1, 2, 4, 4)) | 038 with batch 64 and 102,400 updates (the same number of images seen) | 72.6M | 102,400 | 64 | 2e-4 | 413.6 min on the shared RTX 5070 Ti (nptu), never interrupted | 13.98 | 250 steps: 12.15 (038: 11.42; `result/047-pixel-unet-w128-lr2e4-b64.zip`); at 25,600 / 51,200 / 76,800 updates: 20.89 / 15.91 / 14.07 (038 at the same number of images: 22.77 / 16.42 / 14.62). Ahead during training, level at the end with 100 steps and worse with 250. Unsuccessful attempt. |
| 049-pixel-unet-w128-lr2e4-seed1 | U-Net (128, (1, 2, 4, 4)) | 038 with training seed 1 instead of 0; three more EMA copies kept alongside (no influence on the training) | 72.6M | 51,200 | 128 | 2e-4 | 410.8 min on the 3090 Ti, 577.5 min with the four final scorings | 14.40 | 250 steps: **12.24** (038, the same recipe with seed 0: 11.42; `result/049-pixel-unet-w128-lr2e4-seed1.zip`); at 12,800 / 25,600 / 38,400 updates: 22.81 / 16.36 / 14.57 (038: 22.77 / 16.42 / 14.62). The two seeds agree to 0.06 until three quarters of the training and end 0.58 (100 steps) and 0.82 (250 steps) apart. EMA copies with 250 steps: decay 0.999 / 0.9995 / 0.9997 / template = 11.89 / **11.70** / 11.80 / 12.24. |
| 048-pixel-dit-w384d12-long2 | DiT (patch 4, width 384, depth 12, 6 heads) | 042 continued from its checkpoint; planned to 409,600 updates, stopped at 307,200 because the score had gone flat | 32.5M | 307,200 | 128 | 2e-4 | about 3 h on a Colab A100 on top of 042 | 15.12 | 250 steps: 14.10 (local 14.093; 042: 14.54; images in `result/048-pixel-dit-w384d12-long2.zip`, format checked); DDPM 1,000 steps: 14.70 (`result/048-pixel-dit-w384d12-long2-ddpm1000.zip`), so unlike the U-Net the DiT gains nothing from the full chain; at 256,000 updates: 15.14. Best DiT. |
| 052-pixel-unet-w256-lr2e4 (stopped at about 30,000) | U-Net (256, (1, 2, 4, 4)) | 038 with base width 256 (31 GB of GPU memory at batch 128) | 290.4M | about 30,000 of 51,200 | 128 | 2e-4 | about 5 h on a Colab A100 (14.8 min per 1,600 updates) | 18.25 at 25,600 | 038 at 25,600 updates: 16.42, 045 (width 192): 15.48. Behind both halfway through, at four times the compute of 038, so it was stopped; width stops paying between 192 and 256 with this learning rate. Unsuccessful attempt. Checkpoint of 25,600 to 28,800 updates in `checkpoints/052-pixel-unet-w256-lr2e4.pt`. |
| 053-pixel-unet-w128-lr2e4-cosine | U-Net (128, (1, 2, 4, 4)) | 038 with the cosine noise schedule (Nichol and Dhariwal) instead of the linear one, in training and sampling | 72.6M | 51,200 | 128 | 2e-4 | 218.3 min on a Colab A100 | 15.06 | 250 steps: 14.73 (local 14.722; 038: 11.42; `result/053-pixel-unet-w128-lr2e4-cosine.zip`); at 12,800 / 25,600 / 38,400 updates: 22.55 / 14.40 / 13.57 (038: 22.77 / 16.42 / 14.62). Ahead for three quarters of the training, then worse, and more sampling steps hardly help; the images are cleaner but smoother (the PNG files are 5% smaller). Unsuccessful attempt. |
| 054-pixel-unet-w192-lr2e4-cosine (stopped at about 10,000) | U-Net (192, (1, 2, 4, 4)) | 045 with the cosine noise schedule | 163.4M | about 10,000 of 51,200 | 128 | 2e-4 | 1.2 h on a Colab A100 | - | Started on the strength of 053's lead at 38,400 updates and stopped when 053 ended at 14.73. No score. |
| 055-pixel-unet-w128-lr2e4-decay | U-Net (128, (1, 2, 4, 4)) | 038 with the learning rate decayed from 2e-4 to zero along half a cosine | 72.6M | 51,200 | 128 | 2e-4 -> 0 | 221.3 min on a Colab A100 | 13.41 | 250 steps: 12.50 (local 12.495; 038: 11.42, 049: 12.24; `result/055-pixel-unet-w128-lr2e4-decay.zip`); at 12,800 / 25,600 / 38,400 updates: 22.79 / 15.75 / 13.73 (038: 22.77 / 16.42 / 14.62). The best 100-step score of the width-128 runs, but it gains only 0.9 from 250 steps where the constant-rate runs gain 2.2 to 2.4, so no gain where it counts. Unsuccessful attempt. |
| 056-pixel-dit-w384d12-decay | DiT (patch 4, width 384, depth 12, 6 heads) | 040 with the learning rate decayed from 2e-4 to zero along half a cosine | 32.5M | 102,400 | 128 | 2e-4 -> 0 | 260.6 min on the shared RTX 5070 Ti (nptu), never interrupted | 24.94 | 250 steps: 26.13 (040: 22.91 with 100 steps, 20.59 with 250; `result/056-pixel-dit-w384d12-decay.zip`); at 25,600 / 51,200 / 76,800 updates: 49.72 / 33.46 / 26.83 (040: 49.24 / 33.67 / 27.15). Level until three quarters, then 2 points worse, and more sampling steps hurt. Unsuccessful attempt, as 055 on the U-Net. |
| 058-pixel-unet-w192-lr2e4-seed1 | U-Net (192, (1, 2, 4, 4)) | 045 with training seed 1; two more EMA copies kept alongside; from update 12,800 on the batch goes through in two halves with the gradients added up (one pass of 128 ran out of memory twice on the 24 GB card) | 163M | 51,200 | 128 | 2e-4 | 1,081 min on the RTX 3090 Ti including evaluations and the three final scorings | 14.02 | 250 steps: 12.05; EMA 0.9995 / 0.9997: 11.78 / 11.75; at 12,800 / 25,600 / 38,400 updates: 26.39 / 17.40 / 14.58. Width 192 over two seeds: 10.83 and 12.05 (mean 11.44); width 128 over three seeds: mean 11.51. The width makes no measurable difference; 045 was a lucky draw. |
| 059-pixel-unet-w128-lr2e4-seed2 | U-Net (128, (1, 2, 4, 4)) | 038 with training seed 2; two more EMA copies kept alongside | 72.6M | 51,200 | 128 | 2e-4 | 217.5 min of training on a Colab A100, 286.6 min with the three final scorings | 12.67 | 250 steps: **10.87** (`result/059-pixel-unet-w128-lr2e4-seed2.zip`, format checked); at 12,800 / 25,600 / 38,400 updates: 22.86 / 16.13 / 13.34. EMA copies with 250 steps: decay 0.9995 / 0.9997 / template = 11.36 / 11.15 / 10.87, the reverse of 049. The three seeds of this recipe (038, 049, 059) give 11.42 / 12.24 / 10.87 with 250 steps: mean 11.51, standard deviation 0.69. |
| 061-pixel-unet-w192-lr2e4-seed2 | U-Net (192, (1, 2, 4, 4)) | 045 with training seed 2; two more EMA copies kept alongside | 163M | 51,200 | 128 | 2e-4 | 2,021 min on the GB10 including evaluations and the three final scorings | 13.71 | 250 steps: 12.11; EMA 0.9995 / 0.9997: 12.01 / 12.04; at 12,800 / 25,600 / 38,400 updates: 22.01 / 17.18 / 14.68. Scores computed on the GB10, no zip kept. Width 192 over three seeds: 10.83 / 12.05 / 12.11 (mean 11.66); width 128 over three seeds: 11.42 / 12.24 / 10.87 (mean 11.51). The wider network is not better; the final U-Net is width 128. |
| 060-pixel-dit-w384d12-long3-ema | DiT (patch 4, width 384, depth 12, 6 heads) | 048 continued for 25,600 updates with three more EMA copies, started from the raw weights of update 307,200 | 32.5M | 332,800 | 128 | 2e-4 | about 1 h of training and 1 h of scoring on the shared RTX 5070 Ti (nptu) | 15.21 | 250 steps per EMA decay: 0.999 / 0.9995 / 0.9997 / template 0.9999 = 15.31 / 15.07 / 14.93 / **14.32** (048 at 307,200 updates: 14.10). The opposite of the U-Net (049): on the DiT the longer average is better. The extra training itself did not help. |
| 062-pixel-dit-w384d12-long4-ema | DiT (patch 4, width 384, depth 12, 6 heads) | 060 continued for 76,800 updates with two longer EMA copies, started from the main EMA of update 332,800 | 32.5M | 409,600 | 128 | 2e-4 | about 5 h on the shared RTX 5070 Ti (nptu), one restart after an out-of-memory in the last FID | 15.99 | 250 steps per EMA decay: template 0.9999 / 0.99995 / 0.99998 = 15.72 / 15.13 / 14.48; 100 steps at 358,400 / 384,000 updates: 15.16 / 15.74. The DiT gets worse beyond 307,200 updates (048: 14.10, 060: 14.32, here 15.72); the longer averages score better only because they still hold more of the earlier weights. 048 stays the best DiT. Unsuccessful attempt. |
| 063-pixel-dit-p2-w384d12 | DiT (patch 2, width 384, depth 12, 6 heads; 1,024 tokens) | 040 with patch size 2 instead of 4; the batch of 128 goes through in four parts of 32 with the gradients added up | 32.5M | 102,400 | 128 | 2e-4 | 1,115 min of training on the shared RTX 5070 Ti (nptu), 1,138 min with evaluations; sampling 250 steps 56.9 min | 16.61 | 250 steps: **14.85** (`result/063-pixel-dit-p2-w384d12.zip`, re-scored locally 14.849, format checked); at 25,600 / 51,200 / 76,800 updates: 36.40 / 24.16 / 18.87, against 49.24 / 33.67 / 27.15 / 22.91 and 20.59 for patch 4 (040). Per update the smaller patch is far better at every point; per GPU hour it is not yet: 048 (patch 4, 307,200 updates, about 12 h on the same card) is at 14.10. Continued in 065. |
| 064-pixel-dit-p2-w384d12-b64 | DiT (patch 2, width 384, depth 12, 6 heads; 1,024 tokens) | 063 with batch 64 in one pass and twice the updates (the same number of images); one longer EMA copy kept alongside | 32.5M | 204,800 | 64 | 2e-4 | 1,237 min of training on the RTX 3090 Ti (16 GB), 1,372 min with evaluations and the two final scorings | 14.07 | 250 steps: **12.71**, the best DiT (no zip yet, the scores come from the training script); EMA 0.99995: 13.16. At 51,200 / 102,400 / 153,600 updates: 30.60 / 20.69 / 15.84, against 36.40 / 24.16 / 18.87 / 16.61 for 063 at the same number of images. The smaller batch is better at equal training time and needs no gradient accumulation, so the recipe is a pure configuration change of the notebook. Continued in 067. |
| 065-pixel-dit-p2-w384d12-long | DiT (patch 2, width 384, depth 12, 6 heads; 1,024 tokens) | 063 continued from 102,400 to 204,800 updates, batch 128 in four parts; one longer EMA copy kept alongside | 32.5M | 204,800 | 128 | 2e-4 | about 19 h more on the shared RTX 5070 Ti (nptu), 2,422 min in total with 063 | 13.84 | 250 steps: 13.02; EMA 0.99995: 12.94; 100 steps at 128,000 / 153,600 / 179,200 updates: 15.28 / 13.99 / 13.80. Flat from 153,600 updates on. Twice the images of 064 (batch 64, 12.71) and no better: with batch 128 the extra training buys nothing here. |
| 066-pixel-dit-w384d12-seed1 | DiT (patch 4, width 384, depth 12, 6 heads) | the recipe of 040 / 042 / 048 (307,200 updates) in one piece with training seed 1 | 32.5M | 307,200 | 128 | 2e-4 | 2,163 min of training on the GB10 (about half the RTX 3090 Ti's speed), 2,177 min with evaluations; sampling 250 steps 34.3 min | 15.60 | 250 steps: **14.55** (`result/066-pixel-dit-w384d12-seed1.zip`, re-scored locally 14.549). At 51,200 / 102,400 / 153,600 / 204,800 / 256,000 updates: 33.15 / 22.62 / 18.38 / 16.35 / 15.55, against 33.67 / 22.91 / 17.22 / 15.90 / 15.14 and then 15.12 at 307,200 updates (250 steps: 14.10) for seed 0 (040 / 042 / 048). The two seeds of the patch-4 recipe differ by 0.45 at 250 steps, and both stop improving after about 256,000 updates. |
| 067-pixel-dit-p2-w384d12-b64-long | DiT (patch 2, width 384, depth 12, 6 heads; 1,024 tokens) | 064 continued from its checkpoint from 204,800 to 409,600 updates (twice the length), nothing else changed | 32.5M | 409,600 | 64 | 2e-4 | 2,695 min in total with 064 on the RTX 3090 Ti (about 20 h for the second half; 2 h of it shared with a sampling job) | 15.78 | 250 steps: 16.01; EMA 0.99995: 15.00. 100 steps at 204,800 / 256,000 / 307,200 / 358,400 / 409,600 updates: 14.07 / 13.30 / 13.53 / 14.29 / 15.78; 250 steps at 204,800 / 307,200 / 409,600: 12.71 / **12.35** / 16.01 (the 307,200 state is kept as `checkpoints/067-at-307200.pt`, images in `result/067-at-307200.zip`). The model is best between 256,000 and 307,200 updates and clearly overtrained after that, the same picture as the patch-4 DiT (048 / 062). The gain of 50% more training (0.36) is below the seed spread, so the final notebook stays at 204,800 updates. |
| 068-pixel-dit-p2-w384d12-b64-seed1 | DiT (patch 2, width 384, depth 12, 6 heads; 1,024 tokens) | 064 (the recipe of the final DiT notebook) with training seed 1; the batch of 64 goes through in two halves with the gradients added up (11 GB cap on that machine) | 32.5M | 204,800 | 64 | 2e-4 | 1,124 min of training on the shared RTX 5070 Ti (nptu), 1,147 min with evaluations; sampling 250 steps 56.9 min | 14.42 | 250 steps: **12.93** (`result/068-pixel-dit-p2-w384d12-b64-seed1.zip`, re-scored locally 12.930, file names checked). At 51,200 / 102,400 / 153,600 updates: 30.19 / 20.70 / 16.23, against 30.60 / 20.69 / 15.84 / 14.07 and 12.71 for seed 0 (064). The two seeds of the final DiT recipe differ by 0.22 at 250 steps, mean 12.82. |
| 069-pixel-unet-w128-lr2e4-seed3 | U-Net (base 128, multipliers 1 / 2 / 4 / 4) | 038 (the recipe of the final U-Net notebook) with training seed 3; the batch of 128 goes through in two halves with the gradients added up (128 at once ran out of memory on the 15 GB T4) | 72.6M | 51,200 | 128 | 2e-4 | first 21,600 updates on a Kaggle Tesla T4 (633 min, 47 min per 1,600 updates), the rest on the RTX 3090 Ti (233 min); 866 min in total; sampling 250 steps 38.2 min on the RTX 5070 Ti | 13.87 | 250 steps: **11.62** (`result/069-pixel-unet-w128-lr2e4-seed3.zip`, re-scored locally 11.617). Seeds 0 / 1 / 2 (038, 049, 059): 11.42 / 12.24 / 10.87. |
| 070-pixel-unet-w128-lr2e4-seed4 | U-Net (base 128, multipliers 1 / 2 / 4 / 4) | 038 (the recipe of the final U-Net notebook) with training seed 4; the batch of 128 goes through in two halves with the gradients added up, as in 069 | 72.6M | 51,200 | 128 | 2e-4 | first 25,600 updates on a Kaggle Tesla T4 (636 min, 40 min per 1,600 updates), the rest on the RTX 3090 Ti (204 min); 840 min in total; sampling 250 steps 38.6 min on the RTX 3090 Ti | 13.70 | 250 steps: **11.55** (`result/070-pixel-unet-w128-lr2e4-seed4.zip`, re-scored locally 11.546). The five seeds 0 to 4 of the final U-Net recipe (038, 049, 059, 069, 070): 11.42 / 12.24 / 10.87 / 11.62 / 11.55, mean 11.54, sample standard deviation 0.49. |

The 100-step score does not rank models the way the 250-step score does (2026-11-21). Removing dropout gains 2.65 at 100 steps but 0.83 at 250 on the width-64 model, and the wide model with both changes (035) is ahead of 028 at 100 steps and behind it at 250:

| model | 100 steps | 250 steps |
|---|---|---|
| 027 (width 64) | 18.42 | 15.99 |
| 033 (027, dropout 0) | 15.77 | 15.16 |
| 034 (027, learning rate 2e-4) | 16.95 | 14.28 |
| 028 (width 128) | 15.01 | 12.17 |
| 035 (028, dropout 0 and learning rate 2e-4) | 13.49 | 12.78 |
| 038 (028, learning rate 2e-4) | 13.82 | 11.42 |

Models are compared at 250 steps from here on.

Compute used from 2026-11-22 (measured with `scripts/tools/bench_gpu.py`, training step at batch 128, mixed precision, no data loading): local RTX 3090 Ti about 302 images per second on the width-128 U-Net; Colab A100 607 (U-Net) / 1,419 (DiT width 384, depth 12) at 6.73 compute units per hour; Colab L4 134 / 337 at 1.94 units per hour; the GB10 machine (`nycu-gb10-c`) 143 / 322, free. Batch size hardly changes the throughput (A100 U-Net: 487 / 558 / 607 / 637 images per second at batch 32 / 64 / 128 / 256), and two trainings on one GPU are slower in total than one. Runs 042, 043 and 045 train on Colab A100 sessions, 046 on the GB10, 044 on the 3090 Ti. Images generated on another machine are scored again with the local evaluator.

Training-seed spread (2026-11-23). 038, 049 and 059 are the same recipe (width 128) with training seeds 0, 1 and 2: 11.42, 12.24 and 10.87 with 250 DDIM steps (mean 11.51, standard deviation 0.69; 13.82, 14.40 and 12.67 with 100 steps), while a different sampling seed moves the score by only 0.10. The three runs agree closely until three quarters of the training and separate at the end. Differences below about 1 between two single runs are therefore not evidence: this covers 043 (dropout 0.2, 11.98), 047 (batch 64, 12.15), 055 (learning-rate decay, 12.50) and 045 (width 192, 10.83), which is no better than the best width-128 seed. The EMA length is in the same position: decay 0.9995 against the template's is 11.70 against 12.24 on seed 1 and 11.36 against 10.87 on seed 2. Clear of the spread: 053 (cosine noise schedule, 14.73), 052 (width 256), 046 (learning rate 3e-4, 13.37) and 044 only marginally (attention at 16 x 16, 12.47). A pattern across 053 and 055: runs that look better with 100 steps gain little from 250 steps, so the 100-step score during training is not a guide to the final ranking. More seeds at width 192 are running: 058 (seed 1) and 061 (seed 2).

Seed and machine check (2026-11-22). 038 with 250 DDIM steps (eta 1): seed 12345 gives 11.41, seed 1 gives 11.38, seed 2 gives 11.58 (mean 11.46, standard deviation 0.10). The seed-1 images were generated on the GB10 (torch 2.14) and scored there at 11.385; the same zip scored with the local evaluator gives 11.383, so the evaluators on the other machines agree with the local one to the third decimal. A difference between two runs has to be clearly above 0.2 to 0.3 to count; the variance between two trainings of the same recipe has not been measured.

Palette check (2026-11-23, asked by the user). The real images, each reduced to its own k-means palette, scored against the untouched real images: 16 colours per image give FID 43.72 (RMSE 10.8 / 255), 64 colours 13.14 (RMSE 6.3), 256 colours 4.43 (RMSE 3.7). A model trained on palette images cannot score below these values, and the best run is at 10.76, so palette quantisation of the training data is not pursued.

JPEG check (2026-11-22). The course images are JPEG files of quality 75 with 4:2:0 chroma subsampling, the submission is PNG. Passing the generated images through the same JPEG compression before saving does not help: 038 with DDPM 1,000 steps goes from 10.82 to 11.58, with 250 steps from 11.41 to 11.24, 040 from 20.59 to 20.79. The models have already learned the compression statistics. Not used.

Diagnosis of 028 (`scripts/tools/diagnose_pixel.py`): the real images are noised to step t and denoised back with eta 1, then scored against the real set. For scale, a perfect generator would score about 4 from pure noise (finite-sample effect).

| start step t | 20 | 50 | 100 | 250 | 400 | 550 | 700 | 850 | 999 |
|---|---|---|---|---|---|---|---|---|---|
| every 10th step (as 100-step sampling) | | | 6.91 | 9.35 | 11.19 | 13.23 | 14.01 | 14.55 | 14.80 |
| every step (as DDPM 1,000) | 1.81 | 3.51 | 4.84 | 6.46 | | | | | |

Nearly half of the 100-step FID is already lost below t = 100, and taking every step there recovers only 2 of those 7 points. The low-noise range (fine detail) is where the model and the sampler lose the most.

## Final notebooks (run by the user on the RTX 3090 Ti, 2026-11-27 to 2026-11-29)

Both executed from top to bottom without errors, outputs kept. Export seed 12345. The update counts fall a little short of 51,200 and 204,800 because mixed precision skips the steps whose gradients overflow. The zips are copied to `result/` so that a rebuild of `student_outputs/` cannot lose them.

| Notebook | Recipe | Updates | Training | Export | Local gFID | Script runs of the same recipe |
|---|---|---|---|---|---|---|
| `Lab6_UNet_315834011.ipynb` | U-Net width 128, batch 128, lr 2e-4, dropout 0.1, 800 epochs | 51,181 | 27.5 s per epoch, about 6.1 h | DDPM 1,000 steps, 154 min | **10.82** (`result/notebook-unet-final.zip`); Kaggle public score **11.59** (submission 59091578, 2026-11-29, account `idksilver`, team `315834011`), so Kaggle reads about 0.8 higher than the local evaluator | 250 DDIM steps over five seeds: 11.42 / 12.24 / 10.87 / 11.62 / 11.55; DDPM 1,000 steps of 038: 10.82 |
| `Lab6_DiT_315834011.ipynb` | DiT patch 2, width 384, depth 12, 6 heads, batch 64, lr 2e-4, dropout 0, 1,600 epochs | 204,724 | 43.6 s per epoch, about 19.4 h | DDIM 250 steps, eta 1, 56 min | **13.52** (`result/notebook-dit-final.zip`) | 250 DDIM steps over two seeds (064, 068): 12.71 / 12.93 |

## Encoder (stage 1)

| run | change vs previous | params | epochs | time | final loss | teacher entropy | visual check |
|---|---|---|---|---|---|---|---|
| 001-dino-vit | first run: ViT patch 8, width 192, depth 12; DINO with 2 global (64 px) + 6 local (32 px) crops, batch 256, mixed precision | 5.4M | 800 | 58.8 min | 3.57 (from 8.20) | 2.98 (uniform 8.32) | nearest neighbours of the [CLS] feature are the same kind of flower (mean cosine 0.82 against 0.21 for all pairs); the first three principal components of the patch latents colour the image centre differently from the border, which fits a centred flower but could also be position alone; the first 8 components hold 29% of the variance |

## Decoder (stage 2)

| run | encoder | last K | noise tau | losses | epochs | time | rFID | PSNR |
|---|---|---|---|---|---|---|---|---|
| 002-decoder-l1-perc | 001 | 4 | 0.8 | L1 + perceptual (frozen encoder features, layers 3 / 6 / 9 / 12) | 300 | 27.7 min | 11.93 | 27.09 |
| 003-decoder-gan (stopped at epoch 150) | 001 | 4 | 0.8 | 002 + adversarial loss from epoch 100 (heads on the frozen encoder, hinge, adaptive weight x 0.75, discriminator warmed up for 1 epoch) | 150 of 300 | 19.4 min | 16.01 at epoch 150 (002 at the same epoch: 16.15) | 25.81 (002: 26.36) |
| 008-decoder-tau0 | 001 | 4 | 0 | L1 + perceptual | 300 | 27.7 min | 7.47 | 29.71 |
| 009-decoder-tau05 | 001 | 4 | 0.5 | L1 + perceptual | 300 | 28.1 min | 10.26 | 27.76 |
| 010-decoder-k1 | 001 | 1 | 0.8 | L1 + perceptual | 300 | 27.6 min | 12.16 | 27.01 |
| 012-decoder-k12 | 001 | 12 | 0.8 | L1 + perceptual | 300 | 27.9 min | 9.69 | 28.02 |
| 016-decoder-c16 | 001 + learned bottleneck, 16 channels per token | 4 | 0.3 (on the compressed latent) | L1 + perceptual | 300 | 28.3 min | 34.04 | 23.57 |
| 018-decoder-c32 | 001 + learned bottleneck, 32 channels per token | 4 | 0.3 (on the compressed latent) | L1 + perceptual | 300 | 43.6 min (GPU shared) | 15.03 | 25.91 |
| 024-decoder-c32-tau08 | 001 + learned bottleneck, 32 channels per token | 4 | 0.8 (on the compressed latent) | L1 + perceptual | 300 | 27.6 min | 25.89 | 24.52 |

Number of encoder layers summed into the latent (tau 0.8, 192 dimensions): K = 1 / 4 / 12 gives rFID 12.16 / 11.93 / 9.69 and PSNR 27.01 / 27.09 / 28.02. K = 1 and K = 4 are the same; all 12 layers bring back some low-level detail. K = 8 was not run, and no latent diffusion was trained on K = 1 or 12, because the 192-dimensional latent is no longer the working one (see the bottleneck runs).

Noise augmentation of the decoder input (K = 4, 192-dimensional latent). The gFID columns decode the latents sampled by 005 (same model, same noise), so only the decoder differs:

| decoder | tau | rFID | PSNR | gFID with 005, no guidance | gFID with 005, w = 0.5 |
|---|---|---|---|---|---|
| 008 | 0 | 7.47 | 29.71 | 119.52 | 135.41 |
| 009 | 0.5 | 10.26 | 27.76 | 96.93 | 81.91 |
| 002 | 0.8 | 11.93 | 27.09 | 93.82 | 74.41 |

Less noise gives a better reconstruction of clean latents and a worse image from generated latents. tau 0.8 stays.

003 failed: as soon as the adversarial term switched on, the discriminator's hinge loss went to exactly 2.00 (both logits at zero) and stayed there, while the adaptive weight climbed to about 700 and the L1 loss rose from 0.107 to 0.119. The discriminator had trained for only 63 updates before that. Trained alone against the fixed decoder 002 it does separate real from reconstructed images, but weakly (hinge loss 1.47 after 12 epochs with DiffAugment, 1.37 without).

Probes after that (`scripts/tools/gan_probe.py`, `logs/003-gan-probe.log`): decoder 002 trained for 40 more epochs at learning rate 5e-5 to 1e-5, the discriminator alone for the first 10, the adversarial term for the last 30.

| probe | adversarial weight | discriminator hinge loss at the end | rFID | PSNR |
|---|---|---|---|---|
| control | none | - | 11.67 | 27.15 |
| gan075 | 0.75 | 1.95 (collapsed again, real and fake logits equal) | 11.64 | 27.02 |
| gan010 | 0.1 | 1.52 (alive) | 11.47 | 27.16 |

With a warmed-up discriminator the adaptive weight stays below 1 (it was about 700 in run 003 only because the discriminator's gradient had vanished). Weight 0.1 keeps the discriminator alive and gains 0.2 rFID over the control, which is too small to matter. The adversarial loss in this form is set aside; decoder 002 stays the working decoder.

## Latent diffusion (stage 3)

| run | backbone | decoder | change vs previous | params | updates | batch | lr | time | sampler / steps / seed / guidance | gFID |
|---|---|---|---|---|---|---|---|---|---|---|
| 004-latent-dit | DiT width 384, depth 12, patch 1 | 002 | first latent run: template settings (Adam, EMA 0.9999, dropout 0.1), latents of encoder 001 with K = 4 | 32.6M | 51,200 | 32 | 1e-4 | 23.4 min | DDIM / 100 / 12345 / none, EMA | 121.56 (195.60, 156.22, 136.40 at 12,800 / 25,600 / 38,400 updates) |
| 005-latent-dit-repa | DiT width 384, depth 12, patch 1 | 002 | 004 + REPA head (linear on block 4, predicts the clean latent, weight 0.5) | 32.7M | 51,200 | 32 | 1e-4 | 31.8 min | DDIM / 100 / 12345 / none, EMA | 93.82 (142.52, 116.64, 102.72 at 12,800 / 25,600 / 38,400 updates) |
| 006-latent-unet | U-Net base 256, multipliers (1, 2) | 002 | 004 with the U-Net instead of the DiT | 45.3M | 51,200 | 32 | 1e-4 | 17.7 min | DDIM / 100 / 12345 / none, EMA | 124.44 (315.96, 181.57, 141.69 at 12,800 / 25,600 / 38,400 updates) |
| 007-latent-dit-repa-b256 | DiT width 384, depth 12, patch 1 | 002 | 005 with batch 256 (8 times the samples seen) | 32.7M | 51,200 | 256 | 1e-4 | 82.9 min | DDIM / 100 / 12345 / none, EMA | 76.95 (110.11, 89.26, 80.63 at 12,800 / 25,600 / 38,400 updates) |
| 017-latent-dit-repa-c16 | DiT width 384, depth 12, patch 1 | 016 | 005 on the 16-channel latent of decoder 016 (rFID 34.04) | 32.5M | 51,200 | 32 | 1e-4 | 23.5 min | DDIM / 100 / 12345 / none, EMA | 72.51 (89.74, 81.16, 75.73 at 12,800 / 25,600 / 38,400 updates) |
| 019-latent-dit-repa-c32 | DiT width 384, depth 12, patch 1 | 018 | 017 on the 32-channel latent of decoder 018 (rFID 15.03) | 32.5M | 51,200 | 32 | 1e-4 | 24.8 min | DDIM / 100 / 12345 / none, EMA | 60.96 (78.77, 69.77, 64.43 at 12,800 / 25,600 / 38,400 updates) |
| 020-latent-dit-repa-c16-s2 | DiT width 384, depth 12, patch 1 | 016 | 017 with the latent multiplied by 2 | 32.5M | 51,200 | 32 | 1e-4 | 28.5 min | DDIM / 100 / 12345 / none, EMA | 72.33 (87.32, 79.38, 74.90 at 12,800 / 25,600 / 38,400 updates) |
| 021-latent-dit-repa-c16-s3 | DiT width 384, depth 12, patch 1 | 016 | 017 with the latent multiplied by 3 | 32.5M | 51,200 | 32 | 1e-4 | 23.4 min | DDIM / 100 / 12345 / none, EMA | 71.80 (87.94, 79.15, 74.88 at 12,800 / 25,600 / 38,400 updates) |
| 022-latent-unet-c32 | U-Net base 256, multipliers (1, 2) | 018 | 006 on the 32-channel latent of decoder 018 (no REPA) | 44.6M | 51,200 | 32 | 1e-4 | 18.3 min | DDIM / 100 / 12345 / none, EMA | 80.84 (97.38, 88.21, 83.32 at 12,800 / 25,600 / 38,400 updates) |
| 025-latent-dit-repa-c32-tau08 | DiT width 384, depth 12, patch 1 | 024 | 019 on the latent of decoder 024 (tau 0.8, rFID 25.89) | 32.5M | 51,200 | 32 | 1e-4 | 23.4 min | DDIM / 100 / 12345 / none, EMA | 72.66 (91.73, 81.56, 76.26 at 12,800 / 25,600 / 38,400 updates) |
| 026-latent-dit-c32 | DiT width 384, depth 12, patch 1 | 018 | 019 without the REPA head | 32.5M | 51,200 | 32 | 1e-4 | 25.1 min | DDIM / 100 / 12345 / none, EMA | 63.91 (82.19, 73.06, 67.43 at 12,800 / 25,600 / 38,400 updates) |
| 023-latent-dit-repa-c32-b256 | DiT width 384, depth 12, patch 1 | 018 | 019 with batch 256 (8 times the samples seen) | 32.5M | 51,200 | 256 | 1e-4 | 83.3 min | DDIM / 100 / 12345 / none, EMA | 51.18 (67.19, 59.31, 54.46 at 12,800 / 25,600 / 38,400 updates) |
| 036-latent-dit-repa-c32-b256-drop0-lr2e4 | DiT width 384, depth 12, patch 1 | 018 | 023 with dropout 0.0 and learning rate 2e-4 | 32.5M | 51,200 | 256 | 2e-4 | 155.5 min (shared GPU) | DDIM / 100 / 12345 / none, EMA | 46.68 (023: 51.18). With eta 1 and guidance 0 / 0.5 / 1.0 / 1.5: 43.57 / 41.63 / 40.76 / 42.55, so no better than 023's 39.96 under the final sampler |

Guidance from the REPA head on 005 (same noise, DDIM 100 steps, seed 12345): the noise prediction is pushed away from the one implied by the head's clean-latent estimate, $\hat\epsilon_g = \hat\epsilon + w(\hat\epsilon - \hat\epsilon_{repa})$.

| w | 0 | 0.5 | 1.0 | 1.5 | 2.0 |
|---|---|---|---|---|---|
| gFID | 93.82 | 74.41 | 94.49 | 173.22 | 325.77 |

The same on 007:

| w | 0 | 0.25 | 0.5 | 0.75 |
|---|---|---|---|---|
| gFID | 76.95 | 71.41 | 64.80 | 61.67 |

The same on 017 (16-channel latent):

| w | 0 | 0.5 | 1.0 | 1.5 |
|---|---|---|---|---|
| gFID | 72.51 | 69.18 | 67.63 | 67.93 |

The same on 019 (32-channel latent): w = 0 / 0.5 / 1.0 gives 60.96 / 57.87 / 55.90. With eta 1 and no guidance: 58.51.

Sampler variants on 023 (32-channel latent, batch 256), 100 steps unless noted:

| eta | w = 0 | 0.5 | 1.0 | 1.5 | 2.0 | 3.0 |
|---|---|---|---|---|---|---|
| 0 (deterministic) | 51.18 | 48.82 | 48.07 | 48.84 | - | - |
| 1 (fresh noise at every step) | 46.95 | - | 39.96 | 39.98 | 42.52 | 75.21 |
| 1, 250 steps | - | - | 40.98 | - | 51.33 | - |

Fresh noise and guidance each gain 3 to 4 points alone and 11 together. More steps do not help. The same sampler (eta 1, w = 1.0) on 019 gives 51.15, and eta 1 on the U-Net run 022 gives 77.61 (it has no REPA head, so no guidance).

Diagnosis of 004 (`scripts/tools/diagnose_latent.py`, 2026-11-19). Real latents are noised to step t, denoised back with DDIM (t / 10 steps) and decoded; the FID of those images tells at which noise levels the denoiser loses quality. Clean latents decode to 11.93.

| start step t | signal $\sqrt{\bar\alpha_t}$ | FID |
|---|---|---|
| 100 | 0.946 | 16.99 |
| 250 | 0.722 | 32.66 |
| 400 | 0.440 | 54.17 |
| 550 | 0.214 | 79.87 |
| 700 | 0.083 | 103.93 |
| 850 | 0.026 | 117.62 |
| 999 | 0.006 | 120.35 |

The loss of quality is spread over all noise levels, with a third of it already below t = 250, so the denoiser is weak everywhere and not at one end of the schedule. The online weights score 111.33 from pure noise against 120.35 for the EMA weights in the same test, so the model was still improving quickly when training stopped. The samples have the right layout and colours but neighbouring 8 x 8 patches do not fit together.

Spectrum of the latent (K = 4): per token, the first 8 / 16 / 32 / 64 / 96 / 128 principal components hold 32% / 46% / 63% / 82% / 91% / 96% of the variance. The 192 dimensions are well used, so a fixed PCA projection to a few dozen dimensions would discard much of the latent.

Diagnosis of 017 (16-channel latent, same test; clean latents decode to 34.04):

| start step t | signal | FID |
|---|---|---|
| 100 | 0.946 | 39.79 |
| 250 | 0.722 | 51.60 |
| 400 | 0.440 | 62.95 |
| 550 | 0.214 | 70.49 |
| 700 | 0.083 | 72.09 |
| 999 | 0.006 | 72.31 |

Here the loss sits at low noise: three quarters of it is below t = 400, and nothing more is lost above t = 550, where the noised latent no longer says anything about the image. The compressed latent is close to white (of 1,024 dimensions the first 256 principal components hold 64% of the variance), so noise erases it early, and the linear schedule spends almost half of its steps where nothing is left. Runs 020 and 021 test this by multiplying the latent by 2 and 3. The EMA weights beat the online weights here (72.31 against 78.89). Sampling 017 with eta 1 (fresh noise at every step) instead of eta 0 gives 68.91.

Result of 020 and 021: 72.33 and 71.80 against 72.51 for 017. Moving the schedule towards less noise changes nothing, so the schedule is not what holds the 16-channel model back.
