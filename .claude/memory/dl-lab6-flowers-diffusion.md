---
name: dl-lab6-flowers-diffusion
description: "DL Lab 6 (DDPM image generation on Flowers102 64x64, U-Net + DiT, ranked by FID, due 2026-12-06) status and decisions live in deep-learning/lab-6/CLAUDE.md; read it first"
metadata:
  node_type: memory
  type: project
  originSessionId: ea34519e-07c9-44c2-9789-16e94ae8da8c
  modified: 2026-11-19T02:12:17.685Z
---

DL Lab 6 is unconditional DDPM image generation on Oxford Flowers102 (8,189 images, 64 x 64) with two self-implemented denoisers, a U-Net and a pixel-space DiT, ranked by FID on Kaggle; due 2026-12-06 23:59. Status, rules, template TODOs and open decisions are kept in `deep-learning/lab-6/CLAUDE.md`.

**Why:** same pattern as [[dl-lab5-coco-detection]] and [[dl-lab4-cihp]]: the lab's CLAUDE.md is the single source of truth, so every session starts from the current state.

**How to apply:** read `lab-6/CLAUDE.md` before touching anything in lab-6 and update its Status section after every decision or finished run. Deliverables differ from earlier labs: three separate E3 files (`Lab6_UNet_315834011.ipynb`, `Lab6_DiT_315834011.ipynb`, `Lab6_315834011_report.pdf`) plus `images.zip` on Kaggle. Layout follows [[dl-lab-project-layout]], ignore rules [[per-folder-gitignore]], design choices [[discuss-design-before-code]].
