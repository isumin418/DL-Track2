"""CSV 계약. 헤더는 순서를 검사하고 행은 키 순서와 무관하게 검사한다."""

from math import isfinite

PERF_COLUMNS = (
    "run_id", "experiment_version", "precision", "repeat_idx", "input_tokens",
    "gen_tokens", "prefill_s", "decode_s", "prefill_tps", "decode_tps",
    "peak_mem_bytes", "file_bytes", "status", "exclude_reason",
    "replacement_run_id",
)
QUESTION_ID = "question_id"
CORRECT_ANSWER = "correct_answer"
PRED_COLUMNS = (
    "run_id", "experiment_version",
    QUESTION_ID, "precision", "raw_response", "extracted", CORRECT_ANSWER,
    "verdict", "format_error",
)
KV_COLUMNS = (
    "run_id", "experiment_version",
    "requested_ctx", "effective_ctx", "actual_len", "theory_bytes",
    "observed_bytes", "observe_method",
)
STATUS = ("ok", "failed", "excluded")
PRECISIONS = ("f32", "q8_0", "q4_k_m")
CATEGORY, QUESTION, CHOICES, RATIONALE, EXPRESSION = (
    "category", "question", "choices", "rationale", "expression",
)
QUESTION_FIELDS = (QUESTION_ID, CATEGORY, QUESTION, CHOICES, CORRECT_ANSWER, RATIONALE)
CHOICE_LABELS = ("A", "B", "C", "D")
ARITHMETIC = "산술·수학"
QUESTION_CATEGORIES = ("기초 상식", ARITHMETIC, "논리 추론")
QUESTIONS_PER_CATEGORY = 10
MB = 10**6
KIB = 2**10
MIB = 2**20

SCHEMAS = {"perf": PERF_COLUMNS, "pred": PRED_COLUMNS, "kv": KV_COLUMNS}


def _columns(name):
    if name not in SCHEMAS:
        raise ValueError(f"Unknown schema: {name!r}")
    return SCHEMAS[name]


def validate_columns(name, columns):
    """Raise ValueError for missing, extra, duplicate or reordered columns."""
    expected = _columns(name)
    actual = tuple(columns)
    if actual != expected:
        raise ValueError(f"{name}: expected {expected}, got {actual}")


def _empty(value):
    return value is None or (isinstance(value, str) and not value.strip())


def _number(key, value, *, integer=True, minimum=0):
    try:
        number = int(str(value)) if integer else float(str(value))
    except ValueError:
        raise ValueError(f"Invalid {key}: {value!r}") from None
    if number < minimum or (not integer and not isfinite(number)):
        raise ValueError(f"Invalid {key}: {value!r}")
    return number


def validate_row(name, row):
    """Validate a mapping of native or CSV values without changing it."""
    expected = _columns(name)
    if set(row) != set(expected):
        raise ValueError(f"{name}: unexpected or missing keys: {set(row) ^ set(expected)}")
    if _empty(row["run_id"]) or _empty(row["experiment_version"]):
        raise ValueError("Missing run_id or experiment_version")
    if "precision" in row and row["precision"] not in PRECISIONS:
        raise ValueError("Invalid precision")

    if name == "perf":
        if row["status"] not in STATUS:
            raise ValueError("Invalid status")
        ok = row["status"] == "ok"
        if ok and not _empty(row["replacement_run_id"]):
            raise ValueError("An ok run cannot have a replacement_run_id")
        if ok != _empty(row["exclude_reason"]):
            raise ValueError("exclude_reason must be present only for failed/excluded runs")
        _number("repeat_idx", row["repeat_idx"])
        for key in ("input_tokens", "gen_tokens", "peak_mem_bytes", "file_bytes",
                    "prefill_s", "decode_s", "prefill_tps", "decode_tps"):
            if not ok and _empty(row[key]):
                continue
            value = _number(key, row[key], integer=not key.endswith(("_s", "_tps")))
            if ok and value == 0:
                raise ValueError(f"Expected positive {key}")

    elif name == "pred":
        if _empty(row["question_id"]) or _empty(row["verdict"]):
            raise ValueError("Missing question_id or verdict")
        choices = CHOICE_LABELS
        if row["correct_answer"] not in choices:
            raise ValueError("Invalid correct_answer")
        flag = str(row["format_error"]).lower()
        if flag in ("true", "1"):
            if not _empty(row["extracted"]):
                raise ValueError("Format error with extracted answer")
        elif flag in ("false", "0"):
            if _empty(row["raw_response"]) or row["extracted"] not in choices:
                raise ValueError("Missing response or invalid extracted answer")
        else:
            raise ValueError("Invalid format_error")

    else:
        _number("requested_ctx", row["requested_ctx"], minimum=1)
        capacity = _number("effective_ctx", row["effective_ctx"], minimum=1)
        if _number("actual_len", row["actual_len"]) > capacity:
            raise ValueError("actual_len exceeds effective_ctx")
        _number("theory_bytes", row["theory_bytes"])
        if not _empty(row["observed_bytes"]):
            _number("observed_bytes", row["observed_bytes"])
            if _empty(row["observe_method"]):
                raise ValueError("Missing observe_method")


def model_input(row):
    """Only the question and four ordered choice texts cross the model boundary."""
    return {QUESTION: row[QUESTION],
            CHOICES: {label: row[CHOICES][label] for label in CHOICE_LABELS}}


def validate_question(row):
    """Validate one JSONL object. Arithmetic rows additionally require expression."""
    if not isinstance(row, dict):
        raise ValueError("JSON 객체 필요")
    fields = set(QUESTION_FIELDS)
    if row.get(CATEGORY) == ARITHMETIC:
        fields.add(EXPRESSION)
    if set(row) != fields:
        raise ValueError(f"누락 또는 추가 필드 {sorted(fields ^ set(row))}")
    for field in fields - {CHOICES}:
        if not isinstance(row[field], str) or not row[field].strip():
            raise ValueError(f"{field}에 비어 있지 않은 문자열 필요")
    if row[CATEGORY] not in QUESTION_CATEGORIES:
        raise ValueError(f"{CATEGORY} 유형 오류")
    if row[CORRECT_ANSWER] not in CHOICE_LABELS:
        raise ValueError(f"{CORRECT_ANSWER}에 A~D 중 하나 필요")
    choices = row[CHOICES]
    if not isinstance(choices, dict) or set(choices) != set(CHOICE_LABELS):
        raise ValueError(f"{CHOICES}에 A~D 네 항목 필요")
    if any(not isinstance(v, str) or not v.strip() for v in choices.values()):
        raise ValueError("빈 선택지 또는 문자열이 아닌 선택지")
    if len({" ".join(v.split()).casefold() for v in choices.values()}) != len(CHOICE_LABELS):
        raise ValueError("선택지 중복")


if __name__ == "__main__":
    for name, columns in SCHEMAS.items():
        print(f"{name.upper()}_COLUMNS: {', '.join(columns)}")
