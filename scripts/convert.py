"""Plan HF -> F32 -> two independent GGUF quantizations."""

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from . import run_logged, schema


@dataclass(frozen=True)
class Step:
    precision: str
    output: Path
    command: tuple[str, ...]


def build_plan(hf_dir, converter, quantize, convert_python, output_dir):
    baseline, *targets = schema.PRECISIONS
    outputs = {
        p: Path(output_dir) / f"qwen2.5-0.5b-{p}.gguf" for p in schema.PRECISIONS
    }
    f32 = str(outputs[baseline])
    steps = [Step(baseline, outputs[baseline], (
        str(convert_python), str(converter), str(hf_dir),
        "--outtype", baseline, "--outfile", f32,
    ))]
    for precision in targets:
        steps.append(Step(precision, outputs[precision], (
            str(quantize), f32, str(outputs[precision]), precision.upper(),
        )))
    return steps


def _require_new(path):
    if os.path.lexists(path):
        raise FileExistsError(f"기존 파일 덮어쓰기 거부: {path}")


def _record(step):
    digest = hashlib.sha256()
    size = 0
    with step.output.open("rb") as stream:
        for block in iter(lambda: stream.read(schema.MIB), b""):
            size += len(block)
            digest.update(block)
    if not size:
        raise ValueError(f"빈 변환 결과: {step.output}")
    return {
        "precision": step.precision,
        "path": str(step.output),
        "bytes": size,
        "sha256": digest.hexdigest(),
        "command": list(step.command),
    }


def _execute(steps, manifest, tag):
    outputs = [step.output for step in steps]
    if manifest.resolve() in {path.resolve() for path in outputs}:
        raise ValueError("manifest와 GGUF 경로가 같습니다")
    for path in [*outputs, manifest]:
        _require_new(path)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for step in steps:
        step.output.parent.mkdir(parents=True, exist_ok=True)
        _require_new(step.output)
        code = run_logged.main(["--label", f"convert {step.precision}", "--", *step.command])
        if code:
            return code
        records.append(_record(step))

    with manifest.open("x", encoding="utf-8") as stream:
        json.dump({"llama_cpp_tag": tag, "files": records}, stream,
                  ensure_ascii=False, indent=2)
        stream.write("\n")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-dir", required=True)
    parser.add_argument("--converter", required=True, help="convert_hf_to_gguf.py")
    parser.add_argument("--quantize", required=True, help="llama-quantize.exe")
    parser.add_argument("--convert-python", required=True, help="conversion venv Python path")
    parser.add_argument("--llama-cpp-tag", required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("models/gguf"))
    parser.add_argument("--manifest", type=Path,
                        default=Path("results/processed/convert_manifest.json"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    steps = build_plan(args.hf_dir, args.converter, args.quantize,
                       args.convert_python, args.output_dir)
    if args.dry_run:
        for step in steps:
            print(subprocess.list2cmdline(step.command))
        return 0

    try:
        python = Path(args.convert_python)
        if not python.is_file() or not os.path.dirname(args.convert_python):
            raise ValueError(f"변환용 Python 경로 확인 필요: {python}")
        if Path(os.path.abspath(python)) == Path(sys.executable):
            raise ValueError("측정용 Python과 변환용 Python을 분리하세요")
        return _execute(steps, args.manifest, args.llama_cpp_tag)
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
