"""Synthetic structural fixtures only. Never use these as evaluation questions."""

import json

import pytest

from scripts import schema as s
from scripts import validate as v


@pytest.fixture
def rows():
    result = []
    for category in s.QUESTION_CATEGORIES:
        for _ in range(s.QUESTIONS_PER_CATEGORY):
            index = len(result)
            answer = s.CHOICE_LABELS[index % 4]
            row = {
                s.QUESTION_ID: f"fixture-{index}", s.CATEGORY: category,
                s.QUESTION: f"합성 입력 {index}",
                s.CHOICES: dict(zip(s.CHOICE_LABELS, ("1", "2", "3", "4"))),
                s.CORRECT_ANSWER: answer, s.RATIONALE: "입력에서 제외할 설명",
            }
            if category == s.ARITHMETIC:
                row[s.EXPRESSION] = f"({index % 4} + 0.5) + 1/2"
            result.append(row)
    return result


def write(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")
    return path


def test_valid_set_and_cli(tmp_path, rows, capsys):
    source = write(tmp_path / "source.jsonl", rows)
    inputs = [s.model_input(row) for row in rows]
    assert all(set(i) == {s.QUESTION, s.CHOICES} for i in inputs)
    assert "입력에서 제외할 설명" not in str(inputs)
    target = write(tmp_path / "input.jsonl", inputs)
    assert v.main(["questions", "--jsonl", str(source), "--inputs", str(target)]) == 0
    output = capsys.readouterr().out
    assert output.count("[PASS]") == 6 and "[MANUAL]" in output
    assert "[FAIL]" not in output


@pytest.mark.parametrize("field,value,check", [
    (s.QUESTION_ID, " fixture-1 ", "문항 ID"),
    (s.QUESTION_ID, " ", "문항 형식"),
    (s.CATEGORY, s.ARITHMETIC, "문항 형식"),
    (s.CATEGORY, s.QUESTION_CATEGORIES[-1], "유형별 개수"),
    (s.CORRECT_ANSWER, "A,B", "문항 형식"),
    (s.CORRECT_ANSWER, ["A", "B"], "문항 형식"),
    (s.CORRECT_ANSWER, "B", "정답 위치"),
    (s.RATIONALE, "", "문항 형식"),
    (s.QUESTION, "정답: A", "모델 입력"),
    (s.QUESTION, "힌트. 입력에서 제외할 설명", "모델 입력"),
    (s.QUESTION, "정답은 A.", "모델 입력"),
    (s.CHOICES, {"A": "1", "B": " 1 ", "C": "3", "D": "4"}, "문항 형식"),
    (s.CHOICES, {"A": "1"}, "문항 형식"),
])
def test_invalid_sets(tmp_path, rows, field, value, check):
    rows[0][field] = value
    results = v.validate_questions(write(tmp_path / "set.jsonl", rows))
    assert any(r.name == check and r.status == "FAIL" for r in results)


@pytest.mark.parametrize("expression", ["1", "2**3", "1/0", "abs(-3)", "3 +", "3//1"])
def test_arithmetic_rejected(tmp_path, rows, expression):
    rows[10][s.EXPRESSION] = expression
    results = v.validate_questions(write(tmp_path / "set.jsonl", rows))
    assert any(r.name == "산술 재계산" and r.status == "FAIL" for r in results)


def test_equivalent_answers(tmp_path, rows):
    rows[10][s.CHOICES]["A"] = "6/2"
    results = v.validate_questions(write(tmp_path / "set.jsonl", rows))
    assert any(r.name == "산술 재계산" and r.status == "FAIL" for r in results)


def test_exact_decimal(tmp_path, rows):
    rows[10][s.EXPRESSION] = "(0.3 - 0.2) * 30"
    results = v.validate_questions(write(tmp_path / "set.jsonl", rows))
    assert all(r.status != "FAIL" for r in results)


@pytest.mark.parametrize("field", [s.CORRECT_ANSWER, s.RATIONALE, s.EXPRESSION, "extra"])
def test_input_leak(tmp_path, rows, field, capsys):
    inputs = [s.model_input(row) for row in rows]
    inputs[10][field] = "secret"
    source = write(tmp_path / "source.jsonl", rows)
    target = write(tmp_path / "input.jsonl", inputs)
    assert v.main(["questions", "--jsonl", str(source), "--inputs", str(target)]) == 1
    output = capsys.readouterr().out
    assert "[FAIL] 모델 입력" in output and "secret" not in output


@pytest.mark.parametrize("content", ['{"A":1,"A":2}', "{", "", "null"])
def test_broken_jsonl(tmp_path, content):
    path = tmp_path / "broken.jsonl"
    path.write_text(content, encoding="utf-8")
    assert any(r.status == "FAIL" for r in v.validate_questions(path))
