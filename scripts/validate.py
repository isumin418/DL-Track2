"""Read-only checks for experiment inputs, measurements and submission files."""

import argparse
import ast
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import math
import operator
import re
import stat
import sys
import zipfile
import zlib
from pathlib import Path

from . import schema

(RUN, VERSION, PRECISION, INDEX, INPUT, GENERATED, PREFILL_S, DECODE_S,
 PREFILL_TPS, DECODE_TPS, PEAK, SIZE, STATUS, REASON, REPLACEMENT) = schema.PERF_COLUMNS
OK, FAILED, EXCLUDED = schema.STATUS
METRICS = (PREFILL_S, DECODE_S, PREFILL_TPS, DECODE_TPS, PEAK, SIZE)
CHECKS = (
    "1. CSV 열과 순서", "2. 상태와 필수 값", "3. 측정값 범위", "4. 토큰 수",
    "5. 반복 횟수와 번호", "6. 중복 실행", "7. 제외 사유와 대체 실행",
    "8. 실험 버전", "9. 파일 바이트",
)


@dataclass(frozen=True)
class Result:
    name: str
    status: str
    message: str


def _integer(value):
    try:
        return int(value)
    except ValueError:
        return None


def _positive(value):
    try:
        number = float(value)
    except ValueError:
        return False
    return math.isfinite(number) and number > 0


def _read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        schema.validate_columns("perf", header)
        rows = []
        for fields in reader:
            if not fields:
                continue
            if len(fields) != len(header):
                raise ValueError(f"{reader.line_num}행 열 수 {len(fields)} / {len(header)}")
            rows.append((reader.line_num, dict(zip(header, fields))))
        return rows


def _config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict):
        raise ValueError("설정은 JSON 객체여야 합니다")
    for key in ("n_input", "n_gen", "repeats"):
        if type(config.get(key)) is not int or config[key] <= 0:
            raise ValueError(f"{key} 양의 정수 필요")
    precisions = config.get("precisions", schema.PRECISIONS)
    if (not isinstance(precisions, (list, tuple)) or not precisions
            or any(p not in schema.PRECISIONS for p in precisions)
            or len(set(precisions)) != len(precisions)):
        raise ValueError(f"precisions 설정 오류 {precisions!r}")
    return precisions, config["repeats"], {INPUT: config["n_input"], GENERATED: config["n_gen"]}


def validate_perf(csv_path, config_path):
    try:
        rows = _read_csv(csv_path)
    except (OSError, ValueError, csv.Error) as exc:
        return [Result(CHECKS[0], "FAIL", str(exc))]
    try:
        precisions, repeats, tokens = _config(config_path)
    except (OSError, ValueError) as exc:
        return [Result("실험 설정", "FAIL", str(exc))]

    errors = defaultdict(list)
    counts = Counter()
    seen = {}
    sizes = defaultdict(set)
    versions = set()
    ids = {row[RUN] for _, row in rows if row[RUN].strip()}

    for line, row in rows:
        def issue(check, message):
            errors[check].append(f"{line}행 {message}")

        status, precision = row[STATUS], row[PRECISION]
        version = row[VERSION]
        versions.add(version)
        if not row[RUN].strip() or status not in schema.STATUS:
            issue(2, f"{RUN}={row[RUN]!r}, {STATUS}={status!r}")
        if precision not in precisions:
            issue(5, f"{PRECISION}={precision!r}")
        index = _integer(row[INDEX])
        if index is None or not 1 <= index <= repeats:
            issue(5, f"{INDEX}={row[INDEX]!r}, 허용 1~{repeats}")

        size = _integer(row[SIZE])
        if row[SIZE].strip() and size is None:
            issue(9, f"{SIZE}={row[SIZE]!r} 정수 필요")
        elif size is not None and size > 0:
            sizes[precision].add(size)

        replacement = row[REPLACEMENT]
        if status in (FAILED, EXCLUDED):
            if not row[REASON].strip():
                issue(7, f"{REASON} 누락")
            if replacement.strip() and (replacement == row[RUN] or replacement not in ids):
                issue(7, f"{REPLACEMENT}={replacement!r} 참조 오류")
        if status != OK:
            continue

        missing = [key for key in (*tokens, *METRICS) if not row[key].strip()]
        if missing:
            issue(2, f"누락 {missing}")
        if row[REASON].strip() or replacement.strip():
            issue(2, f"{OK} 행의 {REASON}, {REPLACEMENT}는 비워야 함")
        for key in METRICS:
            value = row[key]
            if not value.strip() or (key == SIZE and size is None):
                continue
            if not _positive(value) or (key == PEAK and _integer(value) is None):
                issue(3, f"{key}={value!r} 범위 또는 형식 오류")
        for key, expected in tokens.items():
            if row[key].strip() and _integer(row[key]) != expected:
                issue(4, f"{key}={row[key]!r}, 기대 {expected}")

        counts[precision] += 1
        key = (version, precision, index)
        if index is not None and key in seen:
            issue(6, f"{seen[key]}행과 중복 {key}")
        seen[key] = line

    for precision in precisions:
        if counts[precision] != repeats:
            errors[5].append(f"{precision} {counts[precision]}회 / 기대 {repeats}회")
    if len(versions) != 1 or any(not v.strip() for v in versions):
        errors[8].append(f"단일 버전 필요 {sorted(versions)}")
    differences = [f"{p} {sorted(values)} B" for p, values in sizes.items() if len(values) > 1]
    evidence = (
        f"스키마와 {len(schema.PERF_COLUMNS)}열 일치", f"{len(rows)}행 검사",
        f"{OK} {sum(counts.values())}행의 양수 범위 검사", f"기준 {tokens}",
        f"유효 횟수 {dict(counts)}, 기준 {repeats}회", f"중복 없는 키 {len(seen)}개",
        f"실행 ID {len(ids)}개와 대조", f"버전 {sorted(versions)}",
        f"정밀도 {len(sizes)}종의 파일 크기 검사",
    )
    results = []
    for number, (name, message) in enumerate(zip(CHECKS, evidence, strict=True), 1):
        if errors[number]:
            results.append(Result(name, "FAIL", " | ".join(errors[number])))
        elif number == 9 and differences:
            results.append(Result(name, "MANUAL", " | ".join(differences)))
        else:
            results.append(Result(name, "PASS", message))
    return results


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_manifest(paths):
    """Preserve path strings. Save relative entries beside their base directory."""
    return {str(path): _sha256(Path(path)) for path in paths}


def validate_hash(manifest_path):
    manifest_path = Path(manifest_path)
    try:
        entries = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        if not isinstance(entries, dict) or not entries:
            raise ValueError("파일 경로와 SHA-256을 담은 객체 필요")
    except (OSError, ValueError) as exc:
        return [Result("manifest", "FAIL", str(exc))]

    results = []
    for name, expected in entries.items():
        try:
            actual = _sha256(manifest_path.parent / name)
        except (OSError, ValueError) as exc:
            results.append(Result(f"SHA-256 {name}", "FAIL", str(exc)))
            continue
        if isinstance(expected, str) and actual == expected.lower():
            results.append(Result(f"SHA-256 {name}", "PASS", actual))
        else:
            results.append(Result(f"SHA-256 {name}", "FAIL", f"기대 {expected!r}, 실제 {actual}"))
    return results


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"중복 JSON 키 {key}")
        result[key] = value
    return result


def _read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line, raw in enumerate(stream, 1):
            try:
                yield line, json.loads(raw, object_pairs_hook=_unique_object)
            except ValueError as exc:
                raise ValueError(f"{line}행 {exc}") from exc


def _calculate(expression):
    """Exact, bounded arithmetic. No Python code is evaluated."""
    if len(expression) > 200 or not re.fullmatch(r"[0-9.()+*/ \t-]+", expression):
        raise ValueError("숫자·괄호·사칙연산만 허용")
    source = expression.strip()
    operators = {ast.Add: operator.add, ast.Sub: operator.sub,
                 ast.Mult: operator.mul, ast.Div: operator.truediv}

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return Fraction(ast.get_source_segment(source, node))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            number = visit(node.operand)
            return -number if isinstance(node.op, ast.USub) else number
        if isinstance(node, ast.BinOp) and type(node.op) in operators:
            return operators[type(node.op)](visit(node.left), visit(node.right))
        raise ValueError("지원하지 않는 연산")

    return visit(ast.parse(source, mode="eval").body)


def _check_arithmetic(row):
    expected = _calculate(row[schema.EXPRESSION])
    matches = []
    for label, value in row[schema.CHOICES].items():
        text = value.strip()
        if len(text) > 200 or not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|[0-9]+/[0-9]+)", text):
            raise ValueError("산술 선택지는 정수·소수·분수로 작성")
        if Fraction(text) == expected:
            matches.append(label)
    if matches != [row[schema.CORRECT_ANSWER]]:
        raise ValueError("계산과 일치하는 유일한 선택지가 지정 정답과 다름")


def _check_input(row, payload):
    expected = schema.model_input(row)
    if payload != expected or set(payload) != {schema.QUESTION, schema.CHOICES}:
        raise ValueError("질문·선택지 외 필드 또는 입력 불일치")
    for text in (payload[schema.QUESTION], *payload[schema.CHOICES].values()):
        rationale = row[schema.RATIONALE].strip()
        if (re.search(r"(?:정답|답|해설|근거|correct_answer|rationale)\s*[:：=]", text, re.I)
                or re.search(r"정답\s*(?:은|는|이|가)\s*[A-D]\b", text, re.I)
                or rationale == text.strip() or (len(rationale) >= 8 and rationale in text)):
            raise ValueError("정답 또는 근거 노출 의심")


def validate_questions(path, inputs=None):
    """Check the final set. Optional input JSONL must match its model view in order."""
    try:
        rows = list(_read_jsonl(path))
        supplied = None if inputs is None else [obj for _, obj in _read_jsonl(inputs)]
    except (OSError, ValueError) as exc:
        return [Result("JSONL", "FAIL", str(exc))]

    categories, answers = Counter(), Counter()
    ids = set()
    errors = defaultdict(list)
    if supplied is not None and len(supplied) != len(rows):
        errors["모델 입력"].append("입력 행 수 불일치")
    for line, row in rows:
        try:
            schema.validate_question(row)
        except ValueError as exc:
            errors["문항 형식"].append(f"{line}행 {exc}")
            continue
        key = row[schema.QUESTION_ID].strip()
        if key in ids:
            errors["문항 ID"].append(f"{line}행 중복")
        ids.add(key)
        categories[row[schema.CATEGORY]] += 1
        answers[row[schema.CORRECT_ANSWER]] += 1
        if row[schema.CATEGORY] == schema.ARITHMETIC:
            try:
                _check_arithmetic(row)
            except (SyntaxError, ValueError, ZeroDivisionError) as exc:
                errors["산술 재계산"].append(f"{line}행 {exc}")
        payload = schema.model_input(row) if supplied is None else (
            supplied[line - 1] if line <= len(supplied) else None)
        try:
            _check_input(row, payload)
        except ValueError as exc:
            errors["모델 입력"].append(f"{line}행 {exc}")

    required = {c: schema.QUESTIONS_PER_CATEGORY for c in schema.QUESTION_CATEGORIES}
    if categories != required:
        errors["유형별 개수"].append(f"실제 {dict(categories)}, 기대 {required}")
    if any(answers[label] not in (7, 8) for label in schema.CHOICE_LABELS):
        errors["정답 위치"].append(f"각 7~8개 필요, 실제 {dict(answers)}")
    evidence = {
        "문항 형식": f"{len(rows)}행의 필드·선택지·단일 정답 검사",
        "문항 ID": f"고유 ID {len(ids)}개",
        "유형별 개수": str(dict(categories)),
        "정답 위치": str(dict(answers)),
        "산술 재계산": f"{categories[schema.ARITHMETIC]}개 수식 검사",
        "모델 입력": "제공된 입력 대조" if supplied is not None else "내부 생성 입력 검사",
    }
    results = []
    for name, evidence_text in evidence.items():
        if errors[name]:
            results.append(Result(name, "FAIL", " | ".join(errors[name])))
        elif errors["문항 형식"] and name != "문항 형식":
            results.append(Result(name, "MANUAL", "형식 오류 수정 후 재검사 필요"))
        else:
            results.append(Result(name, "PASS", evidence_text))
    results.append(Result("독립 검토", "MANUAL",
                          "상식 출처, 논리·산술식과 질문의 일치, 복수 정답·모호성 및 노출 여부 확인"))
    return results


# PRD 9.1 distinguishes the submission tree from the development checkout.
REQUIRED = {
    "README.md", "requirements.txt", "run_all.py", "run_all.ps1", "report.pdf",
    "ai_log.md", "config/experiment.json", "data/questions.jsonl",
    *("scripts/" + x + ".py" for x in ("schema", "validate", "benchmark", "pilot",
                                      "convert", "run_logged", "evaluate", "kv_cache", "analyze")),
    *("results/" + x for x in ("measurements.csv", "predictions.csv", "kv_cache.csv",
                               "table.md", "environment.json")),
}
EXCLUDED_PATHS = {".agents", ".git", ".venv", ".venv-convert", "failures", "__pycache__",
                  ".cache", ".pytest_cache", "agents.md", "skill.md", "assignment.pdf",
                  ".env", "id_rsa", "id_ed25519", "models"}
SECRET = re.compile(rb"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----|(?:hf_|sk-)[a-zA-Z0-9_-]{20,}"
                    rb"|(?:api_key|password|access_token)\s*['\"]?\s*[:=]\s*['\"]?[^\s'\"]{8,}", re.I)


def _check(name, errors, ok):
    return Result(name, "FAIL" if errors else "PASS", " | ".join(errors) if errors else ok)


def _tree(folder, with_sd):
    if not folder.is_dir() or folder.is_symlink():
        raise ValueError(f"missing folder: {folder}")
    required = REQUIRED.copy()
    if with_sd:
        required.update(("results/sd_times.csv", "scripts/sd_benchmark.py"))
    files, errors = {}, []
    for path in folder.rglob("*"):
        rel = path.relative_to(folder).as_posix()
        parts = rel.casefold().split("/")
        if (path.is_symlink() or getattr(path.lstat(), "st_file_attributes", 0)
                & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            errors.append(f"link: {rel}")
            continue
        if (EXCLUDED_PATHS.intersection(parts) or path.suffix.lower() in
                {".gguf", ".safetensors", ".pt", ".pth", ".ckpt", ".pem", ".key", ".pyc"}
                or path.name.startswith(".env.") or path.name.startswith("pytorch_model")):
            errors.append(f"excluded: {rel}")
            continue
        if not path.is_file():
            continue
        files[rel] = path
        if rel in required and not path.stat().st_size:
            errors.append(f"empty: {rel}")
        if path.suffix.lower() in {".txt", ".md", ".json", ".jsonl", ".csv", ".py", ".ps1", ".log"}:
            with path.open("rb") as stream:
                if any(SECRET.search(line) for line in stream):
                    errors.append(f"possible secret: {rel}")
    errors.extend(f"missing: {name}" for name in sorted(required - files.keys()))
    return files, _check("제출 폴더", errors, f"{len(files)} files")


def _archive(path, files):
    errors, seen, matched = [], set(), set()
    if not re.fullmatch(r"\d+_[^_]+_트랙2\.zip", path.name):
        errors.append("학번_이름_트랙2.zip")
    try:
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                name = info.filename
                parts = name.rstrip("/").split("/")
                if (parts[0] != path.stem or any(x in ("", ".", "..") or x.endswith((" ", "."))
                        for x in parts) or "\\" in name or ":" in name or name.casefold() in seen
                        or stat.S_ISLNK(info.external_attr >> 16) or info.flag_bits & 1):
                    errors.append(f"invalid entry: {name}")
                    continue
                seen.add(name.casefold())
                if info.is_dir():
                    if len(parts) > 1 and not any(k.startswith("/".join(parts[1:]) + "/") for k in files):
                        errors.append(f"unexpected directory: {name}")
                    continue
                rel = "/".join(parts[1:])
                if rel not in files or info.file_size != files[rel].stat().st_size:
                    errors.append(f"unexpected or wrong size: {name}")
                    continue
                with archive.open(info) as src:
                    if hashlib.file_digest(src, "sha256").hexdigest() != _sha256(files[rel]):
                        errors.append(f"content mismatch: {name}")
                matched.add(rel)
    except (zipfile.BadZipFile, RuntimeError, EOFError, OSError, ValueError, zlib.error) as exc:
        errors.append(str(exc))
    errors.extend(f"missing: {k}" for k in sorted(files.keys() - matched))
    return _check("ZIP", errors, f"{len(matched)} files verified")


def _pdf_text(path):
    from contextlib import redirect_stdout
    from io import StringIO
    import shutil
    from . import run_logged
    tool = shutil.which("pdftotext")
    if not tool and sys.platform == "win32":
        tool = Path("C:/Program Files/Git/mingw64/bin/pdftotext.exe")
    if not tool or not Path(tool).is_file():
        return None
    output = StringIO()
    with redirect_stdout(output):
        code = run_logged.main(["--", str(tool), "-layout", "-enc", "UTF-8", str(path.resolve()), "-"])
    if code:
        raise ValueError(f"pdftotext exit {code}")
    return output.getvalue()


def _report(files, summary):
    pdf = files["report.pdf"]
    with pdf.open("rb") as stream:
        if stream.read(5) != b"%PDF-":
            raise ValueError("Invalid PDF header")
    text = _pdf_text(pdf)
    if text is None or not text.count("\f"):
        yield Result("PDF", "MANUAL", "pdftotext 또는 페이지 경계 없음. 쪽수·표 확인 필요")
    else:
        pages = text.count("\f")
        yield Result("PDF", "PASS" if pages <= 4 else "FAIL", f"{pages}쪽")
    if not summary:
        yield Result("측정표", "MANUAL", "같은 실행의 --summary 필요")
        return
    from . import analyze
    data = analyze.read_json(summary)
    rows = data["summary"]
    if (data["config"] != analyze.read_json(files["config/experiment.json"])
            or [r[PRECISION] for r in rows] != list(schema.PRECISIONS)
            or any(r[VERSION] != data["config"][VERSION] for r in rows)):
        raise ValueError("summary configuration mismatch")
    for name in analyze.FILES.values():
        recorded = [digest for path, digest in data["sha256"].items()
                    if Path(path.replace(chr(92), "/")).name == name]
        if recorded != [_sha256(files["results/" + name])]:
            raise ValueError(f"{name}: summary input hash mismatch")
    expected = analyze.table(data)
    actual = files["results/table.md"].read_text(encoding="utf-8-sig")
    yield _check("측정표", [] if actual.strip() == expected.strip() else ["summary.json 불일치"],
                 "U8 table.md 일치")
    for row in rows:
        p = row[PRECISION].upper()
        lines = [s for s in (text or "").splitlines() if re.search(rf"\b{p}\b", s, re.I)]
        # The report may wrap rows or change notation. Compare only unambiguous rows.
        values = [re.findall(r"-?\d+(?:\.\d+)?", re.split(rf"\b{p}\b", s, flags=re.I)[1]
                             .replace(",", "")) for s in lines if "±" in s and "%" in s]
        if len(values) != 1 or len(values[0]) < 7:
            yield Result(f"PDF {p}", "MANUAL", "한 줄 표 추출 불가")
            continue
        keys = ("file_MB", "peak_max_MB", DECODE_TPS + "_mean", DECODE_TPS + "_sd",
                "correct", "total", "accuracy_pct")
        errors = [key for key, value in zip(keys, values[0]) if float(value) != round(row[key], 2)]
        yield _check(f"PDF {p}", errors, "크기·메모리·생성 속도·정확도 일치")


def validate_submission(folder, archive=None, summary=None, with_sd=False):
    results = []
    try:
        files, check = _tree(Path(folder), with_sd)
        results.append(check)
        if check.status == "PASS":
            results.extend(_report(files, summary))
        if archive:
            results.append(_archive(Path(archive), files))
        else:
            results.append(Result("ZIP", "MANUAL", "압축 후 --zip 지정"))
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        results.append(Result("제출 검사", "FAIL", str(exc)))
    results.append(Result("직접 검토", "MANUAL",
                          "재현, 문항별 설명, AI 사례 2건과 수정 근거, 한글·그림, 개인정보 확인"))
    return results


def main(argv=None):
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    perf = commands.add_parser("perf")
    perf.add_argument("--csv", required=True)
    perf.add_argument("--config", required=True)
    commands.add_parser("hash").add_argument("--manifest", required=True)
    questions = commands.add_parser("questions")
    questions.add_argument("--jsonl", required=True)
    questions.add_argument("--inputs", help="정답과 근거를 제외한 입력 JSONL")
    submission = commands.add_parser("submission")
    submission.add_argument("--folder", required=True, type=Path)
    submission.add_argument("--zip", type=Path)
    submission.add_argument("--summary", type=Path)
    submission.add_argument("--with-sd", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "submission":
        results = validate_submission(args.folder, args.zip, args.summary, args.with_sd)
    elif args.command == "perf":
        results = validate_perf(args.csv, args.config)
    elif args.command == "questions":
        results = validate_questions(args.jsonl, args.inputs)
    else:
        results = validate_hash(args.manifest)
    for result in results:
        print(f"[{result.status}] {result.name} - {result.message}")
    return int(any(result.status == "FAIL" for result in results))


if __name__ == "__main__":
    raise SystemExit(main())
