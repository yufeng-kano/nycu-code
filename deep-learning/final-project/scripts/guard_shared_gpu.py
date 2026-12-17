"""Run one job on a GPU shared with production services and get out of their way at once.

Adapted from lab-6/scripts/tools/guard_shared_gpu.py. Differences: the job runs in its
own session, and every GPU process in that session counts as the job's own (``uv run``
starts Python as a child process, so the GPU process is not the PID the guard started);
the whole session is killed, not only the started PID; SIGTERM or SIGINT to the guard
kills the job before the guard exits, so a job never runs unguarded.

    python scripts/guard_shared_gpu.py --log LOG [--need MiB] -- COMMAND [ARG ...]

While the job runs, the GPU is checked about once a second. The job is killed (SIGKILL)
the moment another process uses the GPU: a process that was not there at the start, a
process whose GPU memory grew by more than --memory-slack MiB, or a process with non-zero
GPU utilisation. A failed or timed-out nvidia-smi query also kills the job: it must not
run while the GPU cannot be watched. The job is started again after the others have been
silent for --quiet seconds and --need MiB are free, so the command must be resumable.
The guard exits with the job's exit code.
"""

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import FrameType


def query(arguments: list[str]) -> str | None:
    """Output of nvidia-smi, or None when it fails or times out."""
    try:
        result = subprocess.run(
            args=["nvidia-smi", *arguments],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except OSError, subprocess.TimeoutExpired:
        return None
    return result.stdout if result.returncode == 0 else None


def snapshot() -> tuple[dict[int, int], dict[int, float], int] | None:
    """GPU memory per process (MiB), GPU utilisation per process (%), free memory (MiB).

    None when any nvidia-smi query fails: the GPU cannot be watched then.
    """
    # Stop at the first failure, so a hanging nvidia-smi costs one timeout, not three.
    apps_text = query(
        arguments=[
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ]
    )
    if apps_text is None:
        return None
    pmon_text = query(
        arguments=[
            "pmon",
            "-c",
            "1",
            "-s",
            "u",
        ]
    )
    if pmon_text is None:
        return None
    free_text = query(
        arguments=["--query-gpu=memory.free", "--format=csv,noheader,nounits"]
    )
    if free_text is None:
        return None
    memory: dict[int, int] = {}
    for line in apps_text.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            memory[int(parts[0])] = int(parts[1])
    utilisation: dict[int, float] = {}
    # pmon prints "-" for an idle process; only numbers count as activity.
    for line in pmon_text.splitlines():
        parts = line.split()
        if (
            len(parts) >= 4
            and parts[1].isdigit()
            and parts[3].replace(".", "").isdigit()
        ):
            utilisation[int(parts[1])] = float(parts[3])
    free_lines = free_text.strip().splitlines()
    free = int(free_lines[0]) if free_lines and free_lines[0].strip().isdigit() else 0
    return memory, utilisation, free


def session_pids(session: int) -> set[int]:
    """All live processes whose session id is ``session``."""
    pids: set[int] = set()
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            if os.getsid(int(entry.name)) == session:
                pids.add(int(entry.name))
        except ProcessLookupError, PermissionError:
            continue
    return pids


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


def kill_job(process: subprocess.Popen[bytes]) -> None:
    """SIGKILL every process in the job's session and reap the started process."""
    for pid in session_pids(session=process.pid):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            continue
    process.wait()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument(
        "--quiet",
        type=float,
        default=900.0,
    )
    parser.add_argument(
        "--first-quiet",
        type=float,
        default=30.0,
    )
    parser.add_argument(
        "--need",
        type=int,
        default=11500,
    )
    parser.add_argument(
        "--memory-slack",
        type=int,
        default=150,
    )
    parser.add_argument("command", nargs=argparse.REMAINDER)
    arguments = parser.parse_args()
    command: list[str] = arguments.command
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        parser.error(message="missing -- COMMAND")
    log_path = Path(arguments.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(message: str) -> None:
        with log_path.open(mode="a", encoding="utf-8") as handle:
            handle.write(
                f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} [guard {os.getpid()}] {message}\n"
            )

    job: subprocess.Popen[bytes] | None = None

    def stop(signum: int, frame: FrameType | None) -> None:
        # `uv run` forwards the same signal again; a second entry must not interrupt kill_job.
        for ignored in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(ignored, signal.SIG_IGN)
        if job is not None and job.poll() is None:
            kill_job(process=job)
            log(message=f"stopped by signal {signum}, killed the job session {job.pid}")
        else:
            log(message=f"stopped by signal {signum}, no job running")
        sys.exit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGHUP, stop)

    log(message=f"guarding: {' '.join(command)}")
    quiet_needed: float = arguments.first_quiet
    while True:
        # Wait for silence: nobody else active for `quiet_needed` seconds and enough free memory.
        # The empty baseline makes the first snapshot count as activity, so it becomes the baseline.
        baseline: dict[int, int] = {}
        silent_since = time.time()
        log(
            message=f"waiting for {quiet_needed:.0f} s of silence and {arguments.need} MiB free"
        )
        while True:
            time.sleep(2.0)
            state = snapshot()
            if state is None:
                # Nothing is known about the others, so the silence starts over.
                silent_since = time.time()
                continue
            memory, utilisation, free = state
            reason = others_active(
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
        log(
            message=f"start (others hold {sum(baseline.values())} MiB in {len(baseline)} processes, {free} MiB free)"
        )
        job = subprocess.Popen(args=command, start_new_session=True)
        log(message=f"job session {job.pid}")
        own_on_gpu: dict[int, int] = {}
        # Every PID ever seen in the job's session stays the job's own: an exiting process
        # leaves the session before nvidia-smi stops listing it.
        own: set[int] = set()
        # A guard error must never leave the job running unguarded.
        try:
            while True:
                code = job.poll()
                if code is not None:
                    log(message=f"exit {code}")
                    sys.exit(code)
                # Scan before and after the query, so a process that starts or ends in between is still known.
                own |= session_pids(session=job.pid)
                state = snapshot()
                own |= session_pids(session=job.pid)
                if state is None:
                    # The job must not run while the GPU cannot be watched.
                    reason = "nvidia-smi failed, the GPU cannot be watched"
                else:
                    memory, utilisation, _ = state
                    current = {pid: used for pid, used in memory.items() if pid in own}
                    if current.keys() != own_on_gpu.keys():
                        others = {
                            pid: used for pid, used in memory.items() if pid not in own
                        }
                        log(
                            message=f"own GPU processes (pid: MiB): {current}; others: {others}"
                        )
                    own_on_gpu = current
                    reason = others_active(
                        memory=memory,
                        utilisation=utilisation,
                        baseline=baseline,
                        own=own,
                        memory_slack=arguments.memory_slack,
                    )
                if reason:
                    kill_job(process=job)
                    log(message=f"killed the job: {reason}")
                    quiet_needed = arguments.quiet
                    break
        finally:
            if job.poll() is None:
                kill_job(process=job)
                log(message="guard error, killed the job session")


if __name__ == "__main__":
    main()
