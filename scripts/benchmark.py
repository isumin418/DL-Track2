"""Measure a single logged child process. No model or command is selected by default."""

import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import sys

import psutil

from . import run_logged


@dataclass
class Measurement:
    interval_s: float
    launcher_pid: int | None = None
    pid: int | None = None
    peak_mem_bytes: int | None = None
    method: str | None = None
    samples: int = 0
    returncode: int | None = None
    error: str | None = None


def _is_venv_launcher(executable):
    path = Path(executable).absolute()
    return (os.name == "nt" and path.name.lower() in ("python.exe", "pythonw.exe")
            and (path.parent.parent / "pyvenv.cfg").is_file())


def _observe(result, pid, finished, follow_launcher):
    """Sample one PID only. Never add the launcher, parent, or descendants to its peak."""
    result.launcher_pid = pid
    try:
        target = psutil.Process(pid)
        # A Windows venv redirector waits for a separate Python interpreter.
        # Native binaries are measured directly, even if they spawn helpers.
        if follow_launcher:
            while True:
                children = target.children()
                if children:
                    if len(children) != 1:
                        result.error = "Ambiguous venv launcher children"
                        return
                    target = children[0]
                    break
                if finished.wait(result.interval_s):
                    return
        result.pid = target.pid
        while True:
            info = target.memory_info()
            # peak_wset retains earlier transient peaks even after memory is freed.
            peak = getattr(info, "peak_wset", None)
            if peak is not None and peak > 0:
                result.method = "windows_peak_wset"
                value = peak
            elif result.method != "windows_peak_wset":
                result.method = "sampled_rss"
                value = info.rss
            else:
                return
            if value > 0:
                result.peak_mem_bytes = max(result.peak_mem_bytes or 0, value)
                result.samples += 1
            if finished.wait(result.interval_s):
                return
    except psutil.NoSuchProcess:
        # Normal exit may race the final read. Preserve the last observed peak.
        return
    except (psutil.Error, OSError) as exc:
        result.error = str(exc)


def run_process(command, *, interval_s=0.01, timeout=None):
    """Run one argv via run_logged. Stream stdout/stderr and return measurement metadata."""
    if isinstance(command, (str, bytes)) or not command:
        raise ValueError("A nonempty argument list is required")
    if not math.isfinite(interval_s) or interval_s <= 0:
        raise ValueError("interval_s must be finite and positive")
    argv = [os.fspath(arg) for arg in command]
    follow_launcher = _is_venv_launcher(argv[0])
    result = Measurement(interval_s)

    def monitor(pid, finished):
        _observe(result, pid, finished, follow_launcher)

    options = ["--label", "benchmark"]
    if timeout is not None:
        options.extend(["--timeout", str(timeout)])
    result.returncode = run_logged.main([*options, "--", *argv], monitor=monitor)
    if result.peak_mem_bytes is None and not result.error:
        result.error = "No memory observation for the target process"
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval-ms", type=float, default=10)
    parser.add_argument("--timeout", type=float)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if len(args.command) < 2 or args.command[0] != "--":
        parser.error("expected -- COMMAND [ARGS ...]")
    try:
        result = run_process(args.command[1:], interval_s=args.interval_ms / 1000,
                             timeout=args.timeout)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(asdict(result), ensure_ascii=False), file=sys.stderr)
    return result.returncode or int(result.error is not None)


if __name__ == "__main__":
    raise SystemExit(main())
