import json
from pathlib import Path
import zipfile

import pytest

from scripts import analyze, schema, validate as v


@pytest.fixture
def package(tmp_path, monkeypatch):
    folder = tmp_path / "12345_홍길동_트랙2"
    for rel in v.REQUIRED:
        path = folder / rel
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(b"fixture")
    cfg = {"model_id": "fake", "threads": 8, v.VERSION: "test", "repeats": 5}
    rows = [{v.PRECISION: p, v.VERSION: cfg[v.VERSION], "file_MB": 5, "peak_max_MB": 9,
             "bits_per_weight": 8, "correct": 15, "total": 30, "accuracy_pct": 50,
             "compression": 1, "format_errors": 0, "baseline_matches": 30,
             "correct_to_wrong": 0, "wrong_to_correct": 0,
             **{key + suffix: 1 for key in (v.DECODE_TPS, v.PREFILL_TPS)
                for suffix in ("_mean", "_sd", "_ratio")}} for p in schema.PRECISIONS]
    data = {"summary": rows, "config": cfg,
            "sha256": v.make_manifest([folder / "results" / n for n in analyze.FILES.values()])}
    (folder / "config/experiment.json").write_text(json.dumps(cfg))
    (folder / "report.pdf").write_bytes(b"%PDF-1.7")
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps(data))
    table = analyze.table(data)
    (folder / "results/table.md").write_text(table, encoding="utf-8")
    monkeypatch.setattr(v, "_pdf_text", lambda path: table + "\f" * 4)
    archive = folder.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for name in v.REQUIRED:
            z.write(folder / name, folder.name + "/" + name)
    return folder, archive, summary


def test_cli(package, capsys):
    folder, archive, summary = package
    argv = ["submission", "--folder", str(folder), "--zip", str(archive), "--summary", str(summary)]
    assert v.main(argv) == 0
    output = capsys.readouterr().out
    assert "[PASS] ZIP" in output and "[PASS] PDF - 4쪽" in output
    assert output.count("[PASS] PDF ") == 4 and "[MANUAL]" in output
    (folder / "ai_log.md").unlink()
    assert v.main(argv) == 1


@pytest.mark.parametrize("text,status", [
    ("\f" * 5, "FAIL"), ("F32 6 9 1 ± 1 15/30 (50%)\f", "FAIL"),
    ("F32 5 9 1 ± 1 15/30 (50%)\f", "PASS"), (None, "MANUAL"),
])
def test_pdf(package, monkeypatch, text, status):
    monkeypatch.setattr(v, "_pdf_text", lambda path: text)
    checks = {r.name: r.status for r in v.validate_submission(*package)}
    assert checks["PDF F32" if text and "F32" in text else "PDF"] == status


@pytest.mark.parametrize("issue", ["archive", "mismatch", "unsafe", "missing", "name",
                                  "model", "secret", "sd", "table", "cache"])
def test_reject(package, issue):
    root, archive, summary = package
    if issue == "archive":
        archive.write_bytes(b"not zip")
    elif issue == "mismatch":
        (root / "README.md").write_bytes(b"changed")
    elif issue == "unsafe":
        with zipfile.ZipFile(archive, "a") as z:
            z.writestr(root.name + "/../bad", b"bad")
    elif issue == "missing":
        with zipfile.ZipFile(archive, "w"):
            pass
    elif issue == "name":
        archive = archive.rename(root.parent / "wrong.zip")
    elif issue == "model":
        (root / "model.gguf").touch()
    elif issue == "secret":
        (root / "notes.md").write_bytes(b"password = " + b"x" * 12)
    elif issue == "table":
        (root / "results/table.md").write_text("incorrect")
    elif issue == "cache":
        (root / ".cache").mkdir()
    results = v.validate_submission(root, archive, summary, issue == "sd")
    assert any(r.status == "FAIL" and r.name == (
        "ZIP" if issue in ("archive", "mismatch", "unsafe", "missing", "name")
        else "측정표" if issue == "table" else "제출 폴더") for r in results)


def test_installed_reader():
    path = Path(__file__).resolve().parents[1] / "ref/assignment.pdf"
    if not path.exists():
        pytest.skip("local assignment not shipped")
    text = v._pdf_text(path)
    if text is None:
        pytest.skip("no PDF tool")
    assert text.count("\f") == 2 and "제출" in text


def test_changed_source(package):
    (package[0] / "results/measurements.csv").write_bytes(b"modified")
    assert any(r.status == "FAIL" and "input hash" in r.message
               for r in v.validate_submission(*package))
