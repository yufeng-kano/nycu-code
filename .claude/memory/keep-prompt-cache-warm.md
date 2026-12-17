---
name: keep-prompt-cache-warm
description: User wants the session's prompt-cache hit rate kept high during long multi-hour work; how I do it (heartbeat under the cache TTL, small tool output, delegate heavy reading)
metadata:
  type: feedback
---

On 2026-12-17, during the DL final project (long session with background experiments on three machines), the user said "想辦法保持你的 cache rate".

**Why:** not stated. My reading: a long context re-read at full price after an idle gap, or after a compaction, is expensive.

**How to apply (my interpretation, not the user's words):**
- When a session waits on background work for more than about an hour, schedule a recurring check-in under the cache TTL (the harness stated a 1-hour TTL in that session; I used CronCreate `17,47 * * * *`) and make the check-in do real monitoring, so it is not a pure keep-alive.
- Keep each check-in to one compact status command (in that project `scripts/status.sh`) and a one-line reply when nothing changed.
- Keep the context small so compaction comes late: print only filtered tool output, let subagents or workflows read large results and logs, never dump whole workflow results into the main context.
- Delete the cron job when the long work ends.
