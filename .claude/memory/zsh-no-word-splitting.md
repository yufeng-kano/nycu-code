---
name: zsh-no-word-splitting
description: The Bash tool on the user's machine runs zsh, so an unquoted $VAR holding a multi-word command is passed as ONE argument
metadata:
  type: feedback
---

The Bash tool on idk-server runs zsh. Zsh does not split an unquoted `$VAR` into words, so `CMD="scripts/run.sh mod --flag x"; launcher $CMD` hands the launcher a single argument and the job dies at once with `FileNotFoundError: 'scripts/run.sh mod --flag x'` (exit 127 on Colab).

**Why:** this broke a remote launch twice on 2026-12-18 (DL final project: nptu and Colab jobs started with a command stored in a variable), idling nptu about 15 minutes each time and wasting a Colab session start. My interpretation: the mistake is easy to repeat because the same line works in bash.

**How to apply:** write the command out in full on the launcher's line, or use a zsh array (`CMD=(a b c); launcher "${CMD[@]}"`), or wrap the whole thing in `bash -c '...'`. After any remote launch, read the job's first log line before moving on. Related: [[compute-resources-never-idle]].
