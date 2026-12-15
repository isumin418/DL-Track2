"""Run an argv without a shell and preserve failures under the working directory."""

import argparse
import codecs
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from threading import Event

TAIL_BYTES = 64 * 1024
FAILURES = Path("results/failures")


def _new_directory():
    FAILURES.mkdir(parents=True, exist_ok=True)
    number = max((int(p.name) for p in FAILURES.iterdir()
                  if p.name.isdecimal() and p.is_dir()), default=0) + 1
    while True:
        path = FAILURES / f"{number:03d}"
        try:
            path.mkdir()
            return path
        except FileExistsError:
            number += 1


def _git_commit():
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"], capture_output=True,
            timeout=5, encoding="utf-8", errors="replace",
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _pump(pipe, console, capture):
    # read1 streams partial lines. UTF-8 characters may span two reads.
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    while True:
        block = pipe.read1(16384)
        text = decoder.decode(block, final=not block)
        capture(text)
        console.write(text)
        console.flush()
        if not block:
            return


def _stop(process):
    # Windows venv launchers may leave a Python child holding both pipes open.
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5,
            )
        except (OSError, subprocess.TimeoutExpired):
            pass
    if process.poll() is None:
        process.kill()
    process.wait()


def _execute(command, timeout, tail, errors, monitor=None):
    def keep_tail(text):
        tail.extend(text.encode("utf-8"))
        del tail[:-TAIL_BYTES]

    def diagnostic(message):
        print(message, file=sys.stderr, flush=True)
        errors.write(message + "\n")

    try:
        child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 shell=False)
    except OSError as exc:
        diagnostic(f"{command[0]}: {exc}")
        return 127 if isinstance(exc, FileNotFoundError) else 126

    with child, ThreadPoolExecutor(max_workers=3) as workers:
        finished = Event()
        observer = workers.submit(monitor, child.pid, finished) if monitor else None
        out = workers.submit(_pump, child.stdout, sys.stdout, keep_tail)
        err = workers.submit(_pump, child.stderr, sys.stderr, errors.write)
        try:
            code = child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _stop(child)
            code = 124
            timed_out = True
        else:
            timed_out = False
        finally:
            finished.set()
        out.result()
        err.result()
        if observer is not None:
            observer.result()
        if timed_out:
            diagnostic(f"Timeout after {timeout:g} seconds")
        return code


RESOLUTION = """## AI 제안과의 연관성

## AI 오류 여부 판정

## 수정 내용

## 재실행 결과

"""


def main(argv=None, *, monitor=None):
    """Optional monitor(pid, finished_event) runs alongside the child and pipe readers."""
    parser = argparse.ArgumentParser(usage="%(prog)s [--label LABEL] [--timeout SEC] -- COMMAND ...")
    parser.add_argument("--label", default="")
    parser.add_argument("--timeout", type=float)
    argv = sys.argv[1:] if argv is None else argv
    if "--" not in argv:
        parser.error("expected -- before command")
    split = argv.index("--")
    args = parser.parse_args(argv[:split])
    command = argv[split + 1:]
    if not command:
        parser.error("missing command")
    if args.timeout is not None and (not math.isfinite(args.timeout) or args.timeout <= 0):
        parser.error("timeout must be finite and positive")

    started = datetime.now(timezone.utc).isoformat()
    tail = bytearray()
    with tempfile.SpooledTemporaryFile(max_size=1024**2, mode="w+", encoding="utf-8",
                                       newline="") as errors:
        code = _execute(command, args.timeout, tail, errors, monitor)
        if code == 0:
            return 0

        folder = _new_directory()
        with (folder / "stderr.txt").open("x", encoding="utf-8", newline="") as log:
            errors.seek(0)
            shutil.copyfileobj(errors, log)

    environment = {
        "started_at": started,
        "python_version": platform.python_version(),
        "os": platform.platform(),
        "git_commit": _git_commit(),
        "in_venv": sys.prefix != sys.base_prefix,
    }
    metadata = {"command": command, "cwd": str(Path.cwd()), "label": args.label,
                "timeout": args.timeout}
    # The left edge may cut a UTF-8 character. The stream was already decoded
    # with replacement, so only the incomplete leading bytes are discarded.
    files = {
        "command.txt": json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        "stdout_tail.txt": tail.decode("utf-8", errors="ignore"),
        "exit_code.txt": f"{code}\n",
        "environment.json": json.dumps(environment, ensure_ascii=False, indent=2) + "\n",
        "resolution.md": RESOLUTION,
    }
    for name, content in files.items():
        with (folder / name).open("x", encoding="utf-8", newline="") as log:
            log.write(content)
    return code


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace", newline="")
    raise SystemExit(main())
