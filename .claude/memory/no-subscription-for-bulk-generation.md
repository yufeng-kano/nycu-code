---
name: no-subscription-for-bulk-generation
description: "Never generate datasets or bulk LLM/VLM outputs through the Claude Code CLI or subscription; only through an API key the user puts in the project's .env"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 8b71de23-f43f-4d0c-8d93-97bf027c58ca
  modified: 2026-12-17T08:57:11.360Z
---

Do not use the Claude Code CLI (`claude -p`, headless mode) or subagents on the subscription to mass-produce data, such as VLM descriptions of thousands of images. Use an API key from the project's `.env` (gitignored) instead, and create that `.env` with an empty placeholder for the user to fill in.

**Why:** on 2026-12-17 (DL final project, VLM descriptions of 7,007 DermaMNIST images) I proposed a 10-image trial through the CLI's Opus and the user said "先不要 我怕被 ban 你建立一個 .env 我給". The concern is an account ban.

**How to apply:** when a task needs many model calls as data generation, plan for the API from the start, ask for a key via `.env`, and build the code so it can be tested without network until the key arrives. My interpretation: ordinary agent work (coding, review, workflows) on the subscription is fine; the limit is on using it as a bulk inference backend.
