"""Project entry point. --dry-run builds a plan without invoking any stage."""

import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import shutil
import sys
from uuid import uuid4

if __name__ == "__main__":
    sys.dont_write_bytecode = True
from scripts import run_logged, schema

ROOT = Path(__file__).resolve().parent
CONFIG = Path("config/experiment.json")
MANIFEST = Path("results/processed/convert_manifest.json")
QUESTIONS = Path("data/questions.jsonl")
HF = Path("models/qwen2.5-0.5b-instruct-hf")
STAGES = ("setup", "convert", "threads", "benchmark", "evaluate", "kv", "analyze", "validate")
OUTPUTS = {"benchmark": "measurements.csv", "kv": "kv_cache.csv"}


def plan(args, output, tag):
    """Return ordered (stage, module, argv) steps. None denotes an internal operation."""
    stages = list(STAGES) if args.stage == "all" else [args.stage]
    if args.with_sd:
        stages.insert(stages.index("analyze"), "sd")
    inputs = output if args.stage == "all" else args.input_dir
    for stage in stages:
        if stage == "setup":
            yield stage, None, ["environment", str(output / "environment.json")]
        elif stage == "convert":
            if MANIFEST.exists():
                yield stage, None, ["verify-existing", str(MANIFEST)]
            else:
                yield stage, "convert", [
                    "--hf-dir", str(HF), "--convert-python", str(args.convert_python),
                    "--converter", f"bin/llama-src-{tag}/llama.cpp-{tag}/convert_hf_to_gguf.py",
                    "--quantize", f"bin/llama-{tag}/llama-quantize.exe", "--llama-cpp-tag", tag,
                ]
        elif stage == "threads":
            for count in (1, 2, 4, 8):
                yield stage, "pilot", ["--threads", str(count), "--execute"]
        elif stage == "benchmark":
            yield stage, "benchmark", ["series", "--wait-s", str(args.wait_s),
                                       "--retries", str(args.retries), "--execute"]
        elif stage == "evaluate":
            yield stage, "validate", ["questions", "--jsonl", str(QUESTIONS)]
            yield stage, "evaluate", ["--questions", str(QUESTIONS), "--output",
                                      str(output / "predictions.csv"), "--execute"]
        elif stage == "kv":
            yield stage, "kv_cache", ["--experiment", "both", "--execute"]
        elif stage == "analyze":
            yield stage, "analyze", ["--input-dir", str(inputs), "--output-dir", str(output)]
        elif stage == "sd":
            yield stage, "sd_benchmark", ["--output", str(output / "sd_times.csv")]
        elif stage == "validate":
            yield stage, "validate", ["perf", "--csv", str(inputs / "measurements.csv"),
                                      "--config", str(inputs / "experiment.json")]
            yield stage, "validate", ["questions", "--jsonl", str(QUESTIONS)]


def preflight(steps, cfg, args):
    stages = {stage for stage, _, _ in steps}
    if cfg["cpu_only"] is not True:
        yield "cpu_only must be true"
    for name in dict.fromkeys(module for _, module, _ in steps if module):
        if not Path(f"scripts/{name}.py").is_file():
            yield f"pending module: scripts/{name}.py"
    if stages & {"benchmark", "evaluate", "kv"}:
        if type(cfg["threads"]) is not int or cfg["threads"] <= 0:
            yield "threads not fixed: select a common value after the Q8_0 sweep"
    if stages & {"evaluate", "validate"} and not QUESTIONS.is_file():
        yield f"missing questions: {QUESTIONS}"
    if stages & {"threads", "benchmark", "evaluate", "kv"} and "convert" not in stages:
        if not MANIFEST.is_file():
            yield f"missing conversion manifest: {MANIFEST}"
    if "convert" in stages and not MANIFEST.exists():
        for stage, module, argv in steps:
            if module == "convert":
                for flag in ("--hf-dir", "--convert-python", "--converter", "--quantize"):
                    path = Path(argv[argv.index(flag) + 1])
                    if not path.exists():
                        yield f"missing {flag}: {path}"
    if "kv" in stages and not (HF / "config.json").is_file():
        yield "missing original model config.json"
    if args.stage in ("analyze", "validate"):
        files = ["experiment.json", "measurements.csv"]
        if args.stage == "analyze":
            files += ["predictions.csv", "kv_cache.csv"]
        for name in files:
            if not (args.input_dir / name).is_file():
                yield f"missing input: {args.input_dir / name}"
        snapshot = args.input_dir / "experiment.json"
        if snapshot.is_file() and json.loads(snapshot.read_text(encoding="utf-8-sig")) != cfg:
            yield "input configuration differs from the current experiment"


def _save(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def _verify_models():
    entries = json.loads(MANIFEST.read_text(encoding="utf-8-sig"))["files"]
    if sorted(row["precision"] for row in entries) != sorted(schema.PRECISIONS):
        raise ValueError("invalid conversion manifest")
    for entry in entries:
        path = Path(entry["path"])
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != entry["sha256"] or not entry["bytes"] or path.stat().st_size != entry["bytes"]:
            raise ValueError(f"model verification failed: {path}")


def _copy_result(log, output, name):
    # Both series and kv print their newly created CSV path. Never select by mtime.
    paths = [Path(line.strip()) for line in log.splitlines() if Path(line.strip()).name == name]
    if len(paths) != 1 or not paths[0].resolve().is_relative_to(Path("results/processed").resolve()):
        raise ValueError(f"missing or ambiguous stage output: {name}")
    with paths[0].open("rb") as src, (output / name).open("xb") as dst:
        shutil.copyfileobj(src, dst)


def execute(steps, output, cfg):
    output.mkdir(parents=True, exist_ok=False)
    _save(output / "experiment.json", cfg)
    _save(output / "plan.json", {"started_at": datetime.now(timezone.utc).isoformat(),
                                "steps": steps, "python": sys.executable})
    for i, (stage, module, argv) in enumerate(steps, 1):
        print(f"[{stage}]", flush=True)
        if module is None:
            if stage == "setup":
                _save(output / "environment.json", {
                    "python": sys.version, "executable": sys.executable, "os": platform.platform(),
                    "cpu": platform.processor(), "logical_cpus": os.cpu_count(),
                    "free_bytes": shutil.disk_usage(ROOT).free, "git_commit": run_logged._git_commit(),
                })
            else:
                _verify_models()
                print("Verified existing GGUF files")
            continue
        command = [sys.executable, "-B", "-X", "utf8", "-m", f"scripts.{module}", *argv]
        capture = io.StringIO()
        with redirect_stdout(capture):
            code = run_logged.main(["--label", stage, "--", *command])
        log = capture.getvalue()
        print(log, end="", flush=True)
        with (output / f"{i:02d}-{stage}.txt").open("x", encoding="utf-8") as stream:
            stream.write(log)
        if code:
            return code
        if stage in OUTPUTS:
            _copy_result(log, output, OUTPUTS[stage])
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", *STAGES), default="all")
    parser.add_argument("--with-sd", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--input-dir", type=Path, default=Path("results/processed"))
    parser.add_argument("--convert-python", type=Path, default=Path(".venv-convert/Scripts/python.exe"))
    parser.add_argument("--llama-cpp-tag", default="b13304")
    parser.add_argument("--wait-s", type=float, default=0)
    parser.add_argument("--retries", type=int, default=0)
    args = parser.parse_args(argv)
    if args.with_sd and args.stage != "all":
        parser.error("--with-sd requires the full plan")
    if not math.isfinite(args.wait_s) or args.wait_s < 0 or args.retries < 0:
        parser.error("wait and retries must be nonnegative")
    try:
        cfg = json.loads(CONFIG.read_text(encoding="utf-8-sig"))
        output = Path("results/processed") / ("run-" + uuid4().hex)
        steps = list(plan(args, output, args.llama_cpp_tag))
        issues = list(preflight(steps, cfg, args))
        print("DRY RUN" if args.dry_run else "RUN", output)
        if args.dry_run:
            for stage, module, params in steps:
                target = f"scripts.{module}" if module else "internal"
                print(f"[{stage}] {target}", json.dumps(params, ensure_ascii=False))
        for issue in issues:
            print("NOT READY:", issue)
        if args.dry_run:
            return 0
        if issues:
            return 1
        return execute(steps, output, cfg)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    os.chdir(ROOT)
    raise SystemExit(main())
