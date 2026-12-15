"""U5b parser fixture collection. Preview only unless --execute is explicit."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
from uuid import uuid4

from . import benchmark, schema, validate

CONFIG = Path("config/experiment.json")
MANIFEST = Path("results/processed/convert_manifest.json")
RAW = Path("results/raw")
PRECISION = schema.PRECISIONS[1]


def _save(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def pilot(execute, threads):
    config_bytes = CONFIG.read_bytes()
    cfg = json.loads(config_bytes.decode("utf-8-sig"))
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8-sig"))
    entry, = [row for row in manifest["files"] if row["precision"] == PRECISION]
    model = Path(entry["path"])
    engine = Path("bin") / f"llama-{manifest['llama_cpp_tag']}" / "llama-completion.exe"
    if cfg["cpu_only"] is not True or not engine.is_file() or not model.is_file():
        raise ValueError("CPU 설정 또는 로컬 실행 파일·GGUF 경로 확인 필요")
    if model.stat().st_size != entry["bytes"]:
        raise ValueError("GGUF 크기 불일치")

    # Synthetic tokenizer probe only. Actual token counts must come from the log.
    words = "one two three four five six seven eight".split()
    prompt = " ".join(words[i % len(words)] for i in range(cfg["n_input"])).encode("ascii")
    run_id = "pilot-u5b-" + uuid4().hex
    folder = RAW / run_id
    command = [
        str(engine), "--model", str(model), "--offline", "--device", "none",
        "--gpu-layers", "0", "--no-kv-offload", "--no-op-offload", "--fit", "off",
        "--threads", str(threads), "--threads-batch", str(threads),
        "--ctx-size", str(cfg["ctx"]), "--cache-type-k", cfg["kv_dtype"],
        "--cache-type-v", cfg["kv_dtype"], "--seed", str(cfg["seed"]),
        "--temp", "0", "--predict", str(cfg["n_gen"]), "--ignore-eos",
        "--warmup", "--perf", "--no-conversation", "--no-display-prompt",
        "--simple-io", "--log-colors", "off", "--file", str(folder / "prompt.txt"),
    ]
    if not execute:
        print("DRY RUN", json.dumps(command, ensure_ascii=False))
        return 0

    hashes = validate.make_manifest([model, engine])
    if hashes[str(model)] != entry["sha256"]:
        raise ValueError("GGUF SHA-256 불일치")
    folder.mkdir(parents=True, exist_ok=False)
    print(folder.resolve(), flush=True)
    (folder / "prompt.txt").write_bytes(prompt)
    (folder / "experiment.json").write_bytes(config_bytes)
    _save(folder / "run.json", {
        "run_id": run_id, "stage": "pilot", "include_in_aggregate": False,
        "experiment_version": cfg["experiment_version"], "precision": PRECISION,
        "llama_cpp_tag": manifest["llama_cpp_tag"], "command": command,
        "threads": threads, "cwd": str(Path.cwd()), "python": sys.version,
        "os": platform.platform(), "cpu": platform.processor(),
        "sha256": {**hashes, "prompt.txt": hashlib.sha256(prompt).hexdigest(),
                   "experiment.json": hashlib.sha256(config_bytes).hexdigest()},
        "started_at": datetime.now(timezone.utc).isoformat(),
    })
    with (folder / "stdout.txt").open("x", encoding="utf-8", newline="") as out, \
            (folder / "stderr.txt").open("x", encoding="utf-8", newline="") as err, \
            redirect_stdout(out), redirect_stderr(err):
        result = benchmark.run_process(command, timeout=180)
    _save(folder / "measurement.json", asdict(result))
    print(json.dumps(asdict(result), ensure_ascii=False))
    return result.returncode or int(result.error is not None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Run one CPU-only Q8_0 pilot")
    parser.add_argument("--threads", type=int, choices=(1, 2, 4, 8), default=4)
    args = parser.parse_args(argv)
    try:
        return pilot(args.execute, args.threads)
    except (OSError, ValueError, KeyError) as exc:
        print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
