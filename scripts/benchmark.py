"""Measure a single logged child process. No model or command is selected by default."""

import argparse
from dataclasses import asdict, dataclass
from decimal import Decimal
import json
import math
import os
from pathlib import Path
import re
import sys

import psutil

from . import run_logged


@dataclass(frozen=True)
class Timings:
    """One completion timing block. Sampler tokens and decode runs can differ."""
    input_tokens: int
    decode_runs: int
    sampled_tokens: int | None
    prefill_s: float
    decode_s: float
    prefill_tps: float
    decode_tps: float
    gen_tokens: int | None = None


# b13304 common/sampling.cpp and src/llama-context.cpp. Exclude load/total time.
_PREFIX = re.compile(r"\b(common_perf_print|llama_perf_context_print):\s*")
_DECIMAL = r"[0-9]+(?:\.[0-9]+)?"
_EVAL = re.compile(
    rf"(?P<phase>prompt\s+eval|eval)\s+time\s*=\s*(?P<ms>{_DECIMAL})\s*ms\s*/"
    rf"\s*(?P<count>[0-9]+)\s+(?P<unit>tokens|runs)\s*"
    rf"\(\s*{_DECIMAL}\s+ms per token,\s*(?P<tps>{_DECIMAL})\s+tokens per second\s*\)"
)
_SAMPLERS = re.compile(rf"samplers\s+time\s*=\s*{_DECIMAL}\s*ms\s*/\s*([0-9]+)\s+tokens")


def parse_timings(stderr: str) -> Timings:
    """Read exactly one report, preserving the engine's rates and observed counts."""
    phases = {}
    sampled = None
    source = None
    for number, line in enumerate(stderr.splitlines(), 1):
        prefix = _PREFIX.search(line)
        if not prefix:
            continue
        body = line[prefix.end():].strip()
        if body.startswith("samplers time"):
            sample = _SAMPLERS.fullmatch(body)
            if not sample or sampled is not None or phases:
                raise ValueError(f"{number}행 sampler 통계 손상 또는 중복")
            sampled = int(sample[1])
            continue
        if not re.match(r"(?:prompt\s+)?eval\s+time\b", body):
            continue
        match = _EVAL.fullmatch(body)
        if not match:
            raise ValueError(f"{number}행 eval 통계 형식 오류")
        prompt = match["phase"].startswith("prompt")
        if match["unit"] != ("tokens" if prompt else "runs"):
            raise ValueError(f"{number}행 단계별 단위 불일치")
        if prompt in phases or (not prompt and not phases) or source not in (None, prefix[1]):
            raise ValueError(f"{number}행 중복 또는 순서가 잘못된 시간 통계")
        source = prefix[1]
        count = int(match["count"])
        seconds = float(Decimal(match["ms"]) / 1000)
        rate = float(match["tps"])
        if count <= 0 or not all(math.isfinite(x) and x > 0 for x in (seconds, rate)):
            raise ValueError(f"{number}행 유효하지 않은 처리량 또는 시간")
        phases[prompt] = (count, seconds, rate)
    if len(phases) != 2:
        raise ValueError("prompt eval time과 eval time 한 쌍이 필요합니다")
    inputs, prefill_s, prefill_tps = phases[True]
    runs, decode_s, decode_tps = phases[False]
    # b13304 completion accepts prompt AND generated tokens into the sampler.
    # The first output comes from prefill. Do not infer length from --predict.
    generated = None
    if (source == "common_perf_print" and "llama_completion:" in stderr
            and sampled is not None and sampled - inputs == runs + 1):
        generated = sampled - inputs
    return Timings(inputs, runs, sampled, prefill_s, decode_s, prefill_tps, decode_tps,
                   gen_tokens=generated)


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
    parser.add_argument("--parse-log", type=Path, help="Read a saved stderr.txt without running a child")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.parse_log is not None:
        if args.command:
            parser.error("--parse-log cannot be combined with a command")
        try:
            timings = parse_timings(args.parse_log.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            print(exc, file=sys.stderr)
            return 1
        print(json.dumps(asdict(timings)))
        return 0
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
