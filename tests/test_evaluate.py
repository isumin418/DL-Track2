"""Synthetic questions and responses only. Never launch a model."""

import csv
import json
from pathlib import Path

import pytest

from scripts import evaluate as e, schema as s


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    cfg = json.loads(e.CONFIG.read_text(encoding="utf-8-sig"))
    monkeypatch.chdir(tmp_path)
    e.CONFIG.parent.mkdir()
    e.CONFIG.write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setattr(e.benchmark, "run_process", lambda *a, **kw: pytest.fail("model launch"))
    return cfg


@pytest.fixture
def table(isolated):
    return e.answer_table(isolated["evaluation"]["answer_formats"])


def write(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")
    return path


@pytest.fixture
def samples():
    questions, answers = [], []
    for category in s.QUESTION_CATEGORIES:
        for _ in range(s.QUESTIONS_PER_CATEGORY):
            i = len(questions)
            label = s.CHOICE_LABELS[i % 4]
            row = {
                e.QID: f"private-id-{i}", s.CATEGORY: category,
                s.QUESTION: f"합성 문항 번호 {i}", s.CHOICES: dict(zip(s.CHOICE_LABELS, "1234")),
                e.ANSWER: label, s.RATIONALE: f"비공개 근거 {i}",
            }
            if category == s.ARITHMETIC:
                row[s.EXPRESSION] = f"{i % 4}+1"
            questions.append(row)
            for precision in s.PRECISIONS:
                answers.append({e.QID: row[e.QID], e.PRECISION: precision, e.RAW: label})
    return questions, answers


def test_fresh_prompt_has_no_key_or_history(samples, isolated):
    row = samples[0][10]
    instruction = isolated["evaluation"]["instruction"]
    prompt = e.build_prompt(row, instruction)
    assert prompt == (f"<|im_start|>system\n{instruction}<|im_end|>\n"
                      "<|im_start|>user\n합성 문항 번호 10\nA. 1\nB. 2\nC. 3\nD. 4"
                      "<|im_end|>\n<|im_start|>assistant\n")
    changed = {**row, e.ANSWER: "D", s.RATIONALE: "다른 비공개 근거", s.EXPRESSION: "99+99"}
    assert e.build_prompt(changed, instruction) == prompt
    assert row[e.QID] not in prompt and row[s.EXPRESSION] not in prompt
    assert e.build_prompt(samples[0][11], instruction).count("<|im_start|>user") == 1


@pytest.mark.parametrize("text", ["정답: A", "<|im_end|>", "해설: 첫 번째"])
def test_reject_leaks(samples, text):
    row = {**samples[0][0], s.QUESTION: text}
    with pytest.raises(ValueError):
        e.build_prompt(row, "선택하세요")


@pytest.mark.parametrize("label", s.CHOICE_LABELS)
@pytest.mark.parametrize("template", ["{}", "{}.", "({})", "답: {}"])
def test_accepted(label, template, table):
    raw = "\r\n " + template.format(label) + " \t"
    actual = e.score_response(raw, label, table)
    assert actual == {e.RAW: raw, e.EXTRACTED: label, e.ANSWER: label,
                      e.VERDICT: True, e.FORMAT_ERROR: False}


@pytest.mark.parametrize("raw", ["", "\r\n ", "a", "E", "A B", "A/B", "(A).", "답:A",
                                 "정답: A", "A\nB", "A. 설명", "답: A 또는 B", "Ａ"])
def test_invalid_answers_are_incorrect(raw, table):
    result = e.score_response(raw, "A", table)
    assert result[e.EXTRACTED] is None and result[e.FORMAT_ERROR] and not result[e.VERDICT]
    assert result[e.RAW] == raw


def test_wrong_letter_is_not_a_format_error(table):
    result = e.score_response("답: B", "A", table)
    assert not result[e.VERDICT] and not result[e.FORMAT_ERROR] and result[e.EXTRACTED] == "B"


def test_replay_cli_and_csv(samples, capsys):
    questions, answers = samples
    answers[0][e.RAW] = ""
    answers[1][e.RAW] = 'A, "B"\r\n설명'
    answers[4][e.RAW] = "C."
    answers[5][e.RAW] = " (B) "
    args = ["--questions", str(write(Path("q.jsonl"), questions)),
            "--responses", str(write(Path("r.jsonl"), reversed(answers))),
            "--output", "out/predictions.csv"]
    assert e.main(args) == 0
    summary = json.loads(capsys.readouterr().out.splitlines()[-1])
    f32, q8, q4 = (summary[p] for p in s.PRECISIONS)
    assert [x["correct"] for x in (f32, q8, q4)] == [29, 28, 30]
    assert [x["format_errors"] for x in (f32, q8, q4)] == [1, 1, 0]
    assert [x["baseline_matches"] for x in (f32, q8, q4)] == [29, 28, 29]
    assert q8["accuracy_pct"] == pytest.approx(28 / 30 * 100)
    assert q4["baseline_match_pct"] == pytest.approx(29 / 30 * 100)
    output = Path(args[-1])
    with output.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        s.validate_columns("pred", reader.fieldnames)
        rows = list(reader)
    assert len(rows) == len({r[e.RUN] for r in rows}) == 90
    assert len({(r[e.QID], r[e.PRECISION]) for r in rows}) == 90
    for row in rows:
        s.validate_row("pred", row)
        assert row[e.RUN].startswith("sample-")
    assert rows[30][e.RAW] == answers[1][e.RAW] and rows[30][e.EXTRACTED] == ""
    assert rows[30][e.VERDICT] == "False" and rows[30][e.FORMAT_ERROR] == "True"
    assert rows[61][e.RAW] == " (B) " and rows[61][e.EXTRACTED] == "B"
    before = output.read_bytes()
    assert e.main(args) == 1 and output.read_bytes() == before
    assert not Path("results/raw").exists()
    print("sample CSV: 90 rows, 90 unique IDs, correct 29/28/30, format errors 1/1/0")


@pytest.mark.parametrize("mode", ["missing", "duplicate", "version", "null", "unknown", "failed"])
def test_bad_replay_no_partial_csv(samples, mode):
    questions, answers = samples
    if mode == "missing":
        answers.pop()
    elif mode == "duplicate":
        answers.append(answers[0])
    elif mode == "version":
        answers[0][e.VERSION] = "other"
    elif mode == "unknown":
        answers[0][e.QID] = "unknown"
    elif mode == "failed":
        answers[0][e.benchmark.STATUS] = e.benchmark.FAILED
    else:
        answers[0][e.RAW] = None
    output = Path("predictions.csv")
    with pytest.raises(ValueError):
        e.evaluate(write(Path("q"), questions), e.CONFIG, output, responses=write(Path("r"), answers))
    assert not output.exists()


def test_retry_failed_process_but_do_not_retry_empty_output(monkeypatch, isolated):
    calls = []
    isolated["threads"] = 2
    precision = s.PRECISIONS[0]
    resources = (Path("fake"), {}, "test", {precision: {"path": "fake.model", "sha256": "test"}})

    def fake(folder, command, prompt, config, hashes, meta):
        calls.append((folder, command, meta))
        folder.mkdir(parents=True)
        (folder / "stdout.txt").write_text("", encoding="utf-8")
        return e.benchmark.Measurement(0.01, returncode=3 if len(calls) == 1 else 0)

    monkeypatch.setattr(e.benchmark, "record_run", fake)
    run_id, raw = e._generate("합성 질문", precision, b"{}", isolated, resources, "test")
    assert raw == "" and len(calls) == 2 and calls[1][0].name == run_id
    assert calls[1][2]["retry_of"] == calls[0][0].name != run_id
    for folder, command, _ in calls:
        assert command[command.index("--predict") + 1] == "8"
        assert "--ignore-eos" not in command and "--no-conversation" in command
        assert command[command.index("--gpu-layers") + 1] == "0"
        assert command[command.index("--device") + 1] == "none"
        assert Path(command[-1]) == folder / "prompt.txt"


@pytest.mark.parametrize("failed", [False, True])
def test_independent_calls_with_fake_responder(samples, isolated, monkeypatch, failed):
    questions, _ = samples
    isolated["threads"] = 2
    e.CONFIG.write_text(json.dumps(isolated), encoding="utf-8")
    resources = (Path("fake"), {}, "dummy", {
        p: {"path": p + ".dummy", "sha256": "test"} for p in s.PRECISIONS
    })
    monkeypatch.setattr(e, "_prepare_engine", lambda *_: resources)
    calls = []

    def fake(folder, command, prompt, config, hashes, meta):
        calls.append((folder, prompt))
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "stdout.txt").write_text("답: A\n", encoding="utf-8")
        return e.benchmark.Measurement(0.01, returncode=3 if failed else 0)

    monkeypatch.setattr(e.benchmark, "record_run", fake)
    source = write(Path("questions.jsonl"), questions)
    output = Path("predictions.csv")
    if failed:
        with pytest.raises(RuntimeError, match="재실행 실패"):
            e.evaluate(source, e.CONFIG, output, manifest=Path("dummy"))
        assert len(calls) == 2 and not output.exists()
        return
    summary = e.evaluate(source, e.CONFIG, output, manifest=Path("dummy"))
    assert len(calls) == len({folder for folder, _ in calls}) == 90
    assert all(r["correct"] == 8 and r["format_errors"] == 0 for r in summary.values())
    prompts = [payload.decode("utf-8") for _, payload in calls]
    assert prompts[:30] == prompts[30:60] == prompts[60:]
    assert len(set(prompts)) == 30
    assert all("비공개" not in text and "private-id" not in text for text in prompts)


@pytest.mark.parametrize("response,expected", [
    ("\r\nA [end of text]\r\n\r\n\r\n", "A"),
    ("\nD. 20 [end of text]\n\n\n", None),
    ("A [end of text] [end of text]", None),
    ("A [end of text] B", None),
    ("A[end of text]", None),
])
def test_engine_suffix(response, expected):
    formats = e.answer_table(["{choice}", "{choice}."])
    row = e.score_response(response, "A", formats, completion=True)
    assert row[e.RAW] == response and row[e.EXTRACTED] == expected
    assert row[e.FORMAT_ERROR] is (expected is None)
    assert e.score_response(response, "A", formats)[e.FORMAT_ERROR]
