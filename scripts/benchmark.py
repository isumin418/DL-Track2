"""Measure a logged process, parse timings, or schedule CPU performance rounds."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
import time
from uuid import uuid4

import psutil

from . import run_logged, schema, validate

(RUN, VERSION, PRECISION, INDEX, INPUT, GENERATED, PREFILL_S, DECODE_S,
 PREFILL_TPS, DECODE_TPS, PEAK, SIZE, STATUS, REASON, REPLACEMENT) = schema.PERF_COLUMNS
OK, FAILED, EXCLUDED = schema.STATUS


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


def make_prompt(n_input):
    # Keep the U5b probe identical across precisions. Check token counts in the log.
    words = "one two three four five six seven eight".split()
    return " ".join(words[i % len(words)] for i in range(n_input)).encode("ascii")


def completion_command(engine, model, cfg, threads, folder, *, evaluation=False):
    limit = cfg["evaluation"]["max_new_tokens"] if evaluation else cfg["n_gen"]
    return [
        *engine, "--model", str(model), "--offline", "--device", "none",
        "--gpu-layers", "0", "--no-kv-offload", "--no-op-offload", "--fit", "off",
        "--threads", str(threads), "--threads-batch", str(threads),
        "--ctx-size", str(cfg["ctx"]), "--cache-type-k", cfg["kv_dtype"],
        "--cache-type-v", cfg["kv_dtype"], "--seed", str(cfg["seed"]),
        "--temp", "0", "--predict", str(limit),
        *(["--no-escape"] if evaluation else ["--ignore-eos"]),
        "--warmup", "--perf", "--no-conversation", "--no-display-prompt",
        "--simple-io", "--log-colors", "off", "--file", str(folder / "prompt.txt"),
    ]


def _save(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def record_run(folder, command, prompt, config_bytes, hashes, metadata):
    """One fresh process and one append-free raw directory, including on failure."""
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "prompt.txt").write_bytes(prompt)
    (folder / "experiment.json").write_bytes(config_bytes)
    _save(folder / "run.json", {
        **metadata, RUN: folder.name, "command": command,
        "cwd": str(Path.cwd()), "python": sys.version, "os": platform.platform(),
        "cpu": platform.processor(), "started_at": datetime.now(timezone.utc).isoformat(),
        "sha256": {**hashes, "prompt.txt": hashlib.sha256(prompt).hexdigest(),
                   "experiment.json": hashlib.sha256(config_bytes).hexdigest()},
    })
    with (folder / "stdout.txt").open("x", encoding="utf-8", newline="") as out, \
            (folder / "stderr.txt").open("x", encoding="utf-8", newline="") as err, \
            redirect_stdout(out), redirect_stderr(err):
        result = run_process(command, timeout=180)
    _save(folder / "measurement.json", asdict(result))
    return result


def schedule(precisions, repeats):
    """Round zero is a separate full warmup sweep. Measured rounds start at one."""
    for index in range(repeats + 1):
        offset = max(0, index - 1) % len(precisions)
        for precision in precisions[offset:] + precisions[:offset]:
            yield index, precision


def _read_attempt(folder, measurement, cfg, precision, index, size):
    row = dict.fromkeys(schema.PERF_COLUMNS)
    row.update({RUN: folder.name, VERSION: cfg[VERSION], PRECISION: precision, INDEX: index,
                PEAK: measurement.peak_mem_bytes, SIZE: size, STATUS: FAILED})
    if measurement.returncode:
        row[REASON] = f"exit code {measurement.returncode}"
    elif measurement.error or not measurement.peak_mem_bytes:
        row[REASON] = measurement.error or "missing peak memory"
    else:
        try:
            timing = parse_timings((folder / "stderr.txt").read_text(encoding="utf-8"))
        except ValueError as exc:
            row[REASON] = str(exc)
        else:
            row.update({INPUT: timing.input_tokens, GENERATED: timing.gen_tokens,
                        PREFILL_S: timing.prefill_s, DECODE_S: timing.decode_s,
                        PREFILL_TPS: timing.prefill_tps, DECODE_TPS: timing.decode_tps})
            if timing.gen_tokens is None:
                row[REASON] = "unverified generation count"
            elif (row[INPUT], row[GENERATED]) != (cfg["n_input"], cfg["n_gen"]):
                row[STATUS] = EXCLUDED
                row[REASON] = f"token mismatch: {row[INPUT]}/{row[GENERATED]}"
            else:
                row[STATUS] = OK
    schema.validate_row("perf", row)
    return row


def run_series(config_path, manifest_path, *, engine=None, wait_s=0, retries=0):
    """Run one version, returning its unique CSV path and validation results."""
    config_bytes = Path(config_path).read_bytes()
    cfg = json.loads(config_bytes.decode("utf-8-sig"))
    if cfg["cpu_only"] is not True or not isinstance(cfg[VERSION], str) or not cfg[VERSION].strip():
        raise ValueError("CPU 전용 설정과 실험 버전 필요")
    for key in ("threads", "repeats", "n_input", "n_gen", "ctx"):
        if type(cfg[key]) is not int or cfg[key] <= 0:
            raise ValueError(f"{key} 양의 정수 확정 필요")
    if not math.isfinite(wait_s) or wait_s < 0 or type(retries) is not int or retries < 0:
        raise ValueError("대기 시간과 재시도 횟수는 0 이상이어야 합니다")
    precisions = cfg["precisions"]
    if sorted(precisions) != sorted(schema.PRECISIONS):
        raise ValueError("정밀도 세 종류가 각각 한 번씩 필요합니다")
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8-sig"))
    tag = manifest["llama_cpp_tag"]
    if engine is None:
        engine = [str(Path("bin") / f"llama-{tag}" / "llama-completion.exe")]
    entries = manifest["files"]
    models = {entry[PRECISION]: entry for entry in entries}
    if len(entries) != len(precisions) or set(models) != set(precisions):
        raise ValueError("변환 manifest 정밀도 불일치")
    engine_hash = validate.make_manifest([engine[0]])
    for entry in entries:
        path = Path(entry["path"])
        if (path.stat().st_size != entry["bytes"] or entry["bytes"] <= 0
                or validate.make_manifest([path])[str(path)] != entry["sha256"]):
            raise ValueError(f"파일 크기 또는 SHA-256 불일치: {path}")

    prompt = make_prompt(cfg["n_input"])
    batch = "perf-" + uuid4().hex
    output = Path("results/processed") / batch
    output.mkdir(parents=True, exist_ok=False)
    snapshot = output / "experiment.json"
    snapshot.write_bytes(config_bytes)
    csv_path = output / "measurements.csv"
    with csv_path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=schema.PERF_COLUMNS)
        writer.writeheader()
        last_index = 0
        for index, precision in schedule(precisions, cfg["repeats"]):
            entry = models[precision]
            previous = None
            for attempt in range(retries + 1):
                pause = wait_s if index > 1 and index != last_index else 0
                last_index = index
                if pause:
                    time.sleep(pause)
                folder = Path("results/raw") / f"{batch}-{index}-{precision}-{attempt}"
                command = completion_command(engine, entry["path"], cfg, cfg["threads"], folder)
                result = record_run(folder, command, prompt, config_bytes,
                                    {**engine_hash, entry["path"]: entry["sha256"]}, {
                    "batch_id": batch, "stage": "warmup" if not index else "measurement",
                    VERSION: cfg[VERSION], PRECISION: precision, INDEX: index,
                    "attempt": attempt, "wait_s": pause, "llama_cpp_tag": tag,
                    "threads": cfg["threads"],
                })
                row = _read_attempt(folder, result, cfg, precision, index, entry["bytes"])
                _save(folder / "outcome.json", {STATUS: row[STATUS], REASON: row[REASON],
                                               "include_in_aggregate": bool(index and row[STATUS] == OK)})
                if index:
                    if previous is not None:
                        previous[REPLACEMENT] = row[RUN]
                        writer.writerow(previous)
                    if row[STATUS] == OK or attempt == retries:
                        writer.writerow(row)
                    stream.flush()
                if row[STATUS] == OK:
                    break
                previous = row
            if not index and row[STATUS] != OK:
                raise ValueError(f"워밍업 실패 {folder}: {row[REASON]}")
    return csv_path, validate.validate_perf(csv_path, snapshot)


def _series_main(argv):
    parser = argparse.ArgumentParser(description="CPU performance rounds (preview by default)")
    parser.add_argument("--config", type=Path, default=Path("config/experiment.json"))
    parser.add_argument("--manifest", type=Path, default=Path("results/processed/convert_manifest.json"))
    parser.add_argument("--wait-s", type=float, default=0)
    parser.add_argument("--retries", type=int, default=0)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    try:
        if not args.execute:
            cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
            for index, precision in schedule(cfg["precisions"], cfg["repeats"]):
                print("DRY RUN", index or "warmup", precision)
            return 0
        path, checks = run_series(args.config, args.manifest, wait_s=args.wait_s, retries=args.retries)
    except (OSError, ValueError, KeyError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(path)
    for check in checks:
        print(f"[{check.status}] {check.name} - {check.message}")
    return int(any(check.status == "FAIL" for check in checks))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "series":
        return _series_main(argv[1:])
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
