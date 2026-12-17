---
name: git-commit-policy
description: What goes into the nycu-code git repo — report PDFs and memory yes, model weights no
metadata:
  type: feedback
---

In `/jupyter/nycu-code` (remote `yufeng-kano/nycu-code`, **public**):
- Commit the final report PDF (e.g. `HW3_<SID>_report.pdf`) and its LaTeX/figure sources.
- Never commit model weights (`*.pt`, checkpoints); `.gitignore` already has `*.pt`. Datasets and `*.csv` are ignored too.
- Claude memory lives in the repo at `.claude/memory/` and is committed with the work; `/root/.claude/projects/-jupyter-nycu-code/memory` is a symlink to it.

**Why:** user said (2026-10-13) "memory 要進入 git ... pdf 也要記住權重不用".

**How to apply:** when committing, include memory changes and report PDFs, check `git status` for stray weights. The repo is public; on 2026-10-13 I flagged that pushing Lab 3 before its 10/18 deadline publishes the solution, and the user chose to push publicly anyway. Don't re-ask for routine pushes; only flag genuinely new risks (secrets, credentials, large files). Related: [[report-writing-workflow]].

**Push auth:** git uses `gh auth git-credential` (in `/root/.gitconfig`). The `gh` binary vanishes on container restart while the login in `~/.config/gh/hosts.yml` survives, so if push fails with "gh: not found", run `apt-get install -y gh`. The remote also gets commits from another machine (IoT work), so `git pull --rebase` before pushing.

**DL final project (2026-12-17):** asked whether to commit the project code to the public repo, the user answered "有需要就 commit". Standing permission in `deep-learning/final-project`: commit when the work needs it (for example so run records can pin the code version) without asking again. Pushing was not mentioned, so still ask before a push. Never commit `.env`, data, outputs or the official code under `src/drifting-distillation/`.
