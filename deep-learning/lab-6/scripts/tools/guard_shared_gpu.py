"""Run jobs on a GPU that is shared with other people's services, and get out of their way at once.

Usage: python guard_shared_gpu.py --log LOG -- COMMAND [ARG ...] [-- COMMAND [ARG ...] ...]
The commands run one after the other; each must keep its process id (in a shell wrapper, start it with exec). While one runs, the GPU is checked about once a second; the job is killed
immediately when any other process uses the GPU: a process that was not there at the start, a process whose GPU
memory grew by more than --memory-slack MiB, or a process with a non-zero GPU utilisation. The same command is
started again only after the others have been silent for --quiet seconds and --need MiB are free, so a command has
to be resumable (the training scripts resume from their checkpoint; a sampling command simply starts over).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


def query(arguments: list[str]) -> str:
    try:
        return subprocess.run(["nvidia-smi", *arguments], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def snapshot() -> tuple[dict[int, int], dict[int, float], int]:
    """GPU memory per process (MiB), GPU utilisation per process (%), free memory (MiB)."""
    memory: dict[int, int] = {}
    for line in query(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]).splitlines():
        parts: list[str] = [part.strip() for part in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            memory[int(parts[0])] = int(parts[1])
    utilisation: dict[int, float] = {}
    for line in query(["pmon", "-c", "1", "-s", "u"]).splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[1].isdigit() and parts[3].replace(".", "").isdigit():
            utilisation[int(parts[1])] = float(parts[3])
    free_text: str = query(["--query-gpu=memory.free", "--format=csv,noheader,nounits"]).strip().splitlines()[0:1]
    free: int = int(free_text[0]) if free_text and free_text[0].strip().isdigit() else 0
    return memory, utilisation, free


def others_active(
    memory: dict[int, int],
    utilisation: dict[int, float],
    baseline: dict[int, int],
    own: set[int],
    memory_slack: int,
) -> str:
    """Reason why another process counts as using the GPU, or an empty string."""
    for pid, used in memory.items():
        if pid in own:
            continue
        if pid not in baseline:
            return f"new process {pid} with {used} MiB"
        if used > baseline[pid] + memory_slack:
            return f"process {pid} grew from {baseline[pid]} to {used} MiB"
    for pid, value in utilisation.items():
        if pid not in own and value > 0:
            return f"process {pid} at {value:.0f}% GPU"
    return ""


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--quiet", type=float, default=900.0)
    parser.add_argument("--first-quiet", type=float, default=30.0)
    parser.add_argument("--need", type=int, default=13000)
    parser.add_argument("--memory-slack", type=int, default=150)
    parser.add_argument("commands", nargs=argparse.REMAINDER)
    arguments: argparse.Namespace = parser.parse_args()
    commands: list[list[str]] = [[]]
    for token in arguments.commands:
        if token == "--":
            commands.append([])
        else:
            commands[-1].append(token)
    commands = [command for command in commands if command]
    log_path: Path = Path(arguments.log)

    def log(message: str) -> None:
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {message}\n")

    quiet_needed: float = arguments.first_quiet
    for command in commands:
        finished: bool = False
        while not finished:
            # Wait for silence: nobody else active for `quiet_needed` seconds and enough free memory.
            baseline, _, _ = snapshot()
            silent_since: float = time.time()
            while True:
                time.sleep(2.0)
                memory, utilisation, free = snapshot()
                reason: str = others_active(
                    memory=memory,
                    utilisation=utilisation,
                    baseline=baseline,
                    own=set(),
                    memory_slack=arguments.memory_slack,
                )
                if reason:
                    baseline, silent_since = memory, time.time()
                elif time.time() - silent_since >= quiet_needed and free >= arguments.need:
                    baseline = memory
                    break
            log(f"start {' '.join(command)} (others hold {sum(baseline.values())} MiB, {free} MiB free)")
            process: subprocess.Popen = subprocess.Popen(command)
            own: set[int] = {process.pid}
            while True:
                code: int | None = process.poll()
                if code is not None:
                    log(f"exit {code}")
                    if code != 0:
                        log("the command failed, stopping the guard")
                        sys.exit(code)
                    finished = True
                    break
                memory, utilisation, _ = snapshot()
                reason = others_active(
                    memory=memory,
                    utilisation=utilisation,
                    baseline=baseline,
                    own=own,
                    memory_slack=arguments.memory_slack,
                )
                if reason:
                    process.kill()
                    process.wait()
                    log(f"killed the job: {reason}")
                    quiet_needed = arguments.quiet
                    break
    log("all commands finished")


if __name__ == "__main__":
    main()
