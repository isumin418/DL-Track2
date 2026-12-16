"""Score independent four-choice answers from JSONL or an explicit CPU evaluation."""

import argparse
import csv
import json
from pathlib import Path
import sys
from uuid import uuid4

from . import benchmark, schema, validate

(RUN, VERSION, QID, PRECISION, RAW, EXTRACTED, ANSWER, VERDICT, FORMAT_ERROR) = schema.PRED_COLUMNS
CONFIG = Path("config/experiment.json")


def answer_table(formats):
    """Expand literal templates, never search for a letter inside a longer response."""
    if not isinstance(formats, list) or not formats:
        raise ValueError("허용 형식 목록 필요")
    table = {}
    for template in formats:
        if not isinstance(template, str) or template.count("{choice}") != 1:
            raise ValueError("각 형식에 {choice} 한 개 필요")
        for label in schema.CHOICE_LABELS:
            text = template.replace("{choice}", label)
            if text in table or text != text.strip():
                raise ValueError("중복 형식 또는 바깥 공백")
            table[text] = label
    return table


def build_prompt(question, instruction):
    """Qwen single-turn template. Never interpolate the answer record or past turns."""
    schema.validate_question(question)
    payload = schema.model_input(question)
    validate._check_input(question, payload)
    lines = [payload[schema.QUESTION]]
    lines.extend(f"{label}. {payload[schema.CHOICES][label]}" for label in schema.CHOICE_LABELS)
    if any("<|" in text for text in [instruction, *lines]):
        raise ValueError("대화 제어 토큰을 포함한 입력")
    return (f"<|im_start|>system\n{instruction}<|im_end|>\n"
            "<|im_start|>user\n" + "\n".join(lines) +
            "<|im_end|>\n<|im_start|>assistant\n")


def score_response(raw, correct, table, *, completion=False):
    if not isinstance(raw, str) or correct not in schema.CHOICE_LABELS:
        raise ValueError("응답 문자열과 올바른 정답 문자 필요")
    # b13304 tools/completion/completion.cpp appends this literal on EOG.
    # Strip it once only for engine stdout, retaining the original CSV field.
    text = raw.rstrip("\r\n").removesuffix(" [end of text]") if completion else raw
    extracted = table.get(text.strip())
    return {RAW: raw, EXTRACTED: extracted, ANSWER: correct,
            VERDICT: extracted == correct, FORMAT_ERROR: extracted is None}


def _replay(path, expected, version):
    """An explicit empty string is a non-answer. A missing record is an input error."""
    responses = {}
    for line, item in validate._read_jsonl(path):
        if not isinstance(item, dict) or not {QID, PRECISION, RAW} <= item.keys():
            raise ValueError(f"응답 {line}행 필수 필드 누락")
        key = item[QID], item[PRECISION]
        if not all(isinstance(part, str) for part in key) or key not in expected or key in responses:
            raise ValueError(f"응답 {line}행 미등록 또는 중복 문항·정밀도")
        if item.get(VERSION, version) != version:
            raise ValueError(f"응답 {line}행 실험 버전 불일치")
        if item.get(benchmark.STATUS, benchmark.OK) != benchmark.OK:
            raise ValueError(f"응답 {line}행 실행 실패 또는 제외, 재실행 필요")
        if not isinstance(item[RAW], str):
            raise ValueError(f"응답 {line}행 문자열 필요")
        responses[key] = item[RAW]
    if responses.keys() != expected:
        raise ValueError(f"응답 {len(expected - responses.keys())}건 누락")
    return responses


def summarize(rows):
    """Summarize typed rows, matching only valid choices against the F32 baseline."""
    baseline = {r[QID]: r[EXTRACTED] for r in rows if r[PRECISION] == schema.PRECISIONS[0]}
    summary = {}
    for precision in schema.PRECISIONS:
        group = [r for r in rows if r[PRECISION] == precision]
        correct = sum(r[VERDICT] for r in group)
        matches = sum(not r[FORMAT_ERROR] and r[EXTRACTED] == baseline[r[QID]] for r in group)
        summary[precision] = {
            "total": len(group), "correct": correct, "accuracy_pct": 100 * correct / len(group),
            "format_errors": sum(r[FORMAT_ERROR] for r in group),
            "baseline_matches": matches, "baseline_match_pct": 100 * matches / len(group),
        }
    return summary


def _prepare_engine(cfg, manifest_path):
    if cfg["cpu_only"] is not True or type(cfg["threads"]) is not int or cfg["threads"] <= 0:
        raise ValueError("CPU 전용 설정과 확정된 스레드 수 필요")
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8-sig"))
    tag = manifest["llama_cpp_tag"]
    engine = Path("bin") / f"llama-{tag}" / "llama-completion.exe"
    entries = {entry[PRECISION]: entry for entry in manifest["files"]}
    if len(manifest["files"]) != len(entries) or set(entries) != set(schema.PRECISIONS):
        raise ValueError("변환 manifest 정밀도 불일치")
    engine_hash = validate.make_manifest([engine])
    for entry in entries.values():
        model = Path(entry["path"])
        if (not model.stat().st_size or model.stat().st_size != entry["bytes"]
                or validate.make_manifest([model])[str(model)] != entry["sha256"]):
            raise ValueError(f"모델 크기 또는 해시 불일치: {model}")
    return engine, engine_hash, tag, entries


def _generate(prompt, precision, config_bytes, cfg, resources, batch):
    """Only the sanitized prompt reaches the engine. Retry process failure once."""
    engine, engine_hash, tag, entries = resources
    entry = entries[precision]
    previous = None
    for attempt in range(2):
        folder = Path("results/raw") / ("eval-" + uuid4().hex)
        command = benchmark.completion_command(
            [str(engine)], entry["path"], cfg, cfg["threads"], folder, evaluation=True)
        result = benchmark.record_run(
            folder, command, prompt.encode("utf-8"), config_bytes,
            {**engine_hash, entry["path"]: entry["sha256"]},
            {"stage": "accuracy", "batch_id": batch, VERSION: cfg[VERSION],
             PRECISION: precision, "llama_cpp_tag": tag, "attempt": attempt,
             "retry_of": previous, "threads": cfg["threads"]})
        if result.returncode == 0:
            with (folder / "stdout.txt").open(encoding="utf-8", newline="") as stream:
                return folder.name, stream.read()
        previous = folder.name
    raise RuntimeError(f"재실행 실패, 채점 중단: {previous}")


def evaluate(questions_path, config_path, output, *, responses=None, manifest=None):
    """Choose exactly one response source. Refuse to overwrite previous predictions."""
    if (responses is None) == (manifest is None):
        raise ValueError("응답 파일 또는 실행용 manifest 중 하나만 지정")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"기존 예측 파일 보존: {output}")
    config_bytes = Path(config_path).read_bytes()
    cfg = json.loads(config_bytes.decode("utf-8-sig"))
    version = cfg[VERSION]
    if not isinstance(version, str) or not version.strip():
        raise ValueError("실험 버전 필요")
    if sorted(cfg["precisions"]) != sorted(schema.PRECISIONS):
        raise ValueError("정밀도 설정 불일치")
    policy = cfg["evaluation"]
    if (type(policy["max_new_tokens"]) is not int or policy["max_new_tokens"] != 8
            or not isinstance(policy["instruction"], str) or not policy["instruction"].strip()):
        raise ValueError("8토큰 제한과 공통 지시문 필요")
    table = answer_table(policy["answer_formats"])
    questions = [row for _, row in validate._read_jsonl(questions_path)]
    if not questions:
        raise ValueError("빈 문항 파일")
    prompts = [build_prompt(q, policy["instruction"]) for q in questions]
    if len({q[QID].strip() for q in questions}) != len(questions):
        raise ValueError("문항 ID 중복")

    batch = ("sample-" if responses is not None else "eval-") + uuid4().hex
    if responses is not None:
        expected = {(q[QID], p) for q in questions for p in cfg["precisions"]}
        answers = _replay(responses, expected, version)
    else:
        checks = validate.validate_questions(questions_path)
        failures = [c.message for c in checks if c.status == "FAIL"]
        if failures:
            raise ValueError(" | ".join(failures))
        resources = _prepare_engine(cfg, manifest)

    rows = []
    for precision in cfg["precisions"]:
        for question, prompt in zip(questions, prompts, strict=True):
            if responses is not None:
                run_id = f"{batch}-{len(rows) + 1}"
                raw = answers[question[QID], precision]
            else:
                run_id, raw = _generate(prompt, precision, config_bytes, cfg, resources, batch)
            row = {RUN: run_id, VERSION: version, QID: question[QID], PRECISION: precision,
                   **score_response(raw, question[ANSWER], table, completion=responses is None)}
            schema.validate_row("pred", row)
            rows.append(row)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=schema.PRED_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return summarize(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--responses", type=Path, help="Replay JSONL without model execution")
    source.add_argument("--execute", action="store_true", help="Run CPU inference on a validated set")
    parser.add_argument("--manifest", type=Path, default=Path("results/processed/convert_manifest.json"))
    args = parser.parse_args(argv)
    mode = "eval" if args.execute else "sample"
    output = args.output or Path("results/processed") / f"{mode}-{uuid4().hex}" / "predictions.csv"
    try:
        summary = evaluate(args.questions, args.config, output, responses=args.responses,
                           manifest=args.manifest if args.execute else None)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(output)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
