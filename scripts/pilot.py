"""U5b parser fixture collection. Preview only unless --execute is explicit."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from uuid import uuid4

from . import benchmark, schema, validate

CONFIG = Path("config/experiment.json")
MANIFEST = Path("results/processed/convert_manifest.json")
RAW = Path("results/raw")
PRECISION = schema.PRECISIONS[1]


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

    prompt = benchmark.make_prompt(cfg["n_input"])
    run_id = "pilot-u5b-" + uuid4().hex
    folder = RAW / run_id
    command = benchmark.completion_command([str(engine)], model, cfg, threads, folder)
    if not execute:
        print("DRY RUN", json.dumps(command, ensure_ascii=False))
        return 0

    hashes = validate.make_manifest([model, engine])
    if hashes[str(model)] != entry["sha256"]:
        raise ValueError("GGUF SHA-256 불일치")
    print(folder.resolve(), flush=True)
    result = benchmark.record_run(folder, command, prompt, config_bytes, hashes, {
        "stage": "pilot", "include_in_aggregate": False,
        benchmark.VERSION: cfg[benchmark.VERSION], benchmark.PRECISION: PRECISION,
        "llama_cpp_tag": manifest["llama_cpp_tag"], "threads": threads,
    })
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
