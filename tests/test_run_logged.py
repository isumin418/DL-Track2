"""Exercise the real CLI in an isolated working directory."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.fixture
def run(tmp_path):
    root = Path(__file__).resolve().parents[1]

    def invoke(*command, options=()):
        return subprocess.run(
            [sys.executable, "-B", "-m", "scripts.run_logged", *options, "--", *command],
            cwd=tmp_path, capture_output=True, encoding="utf-8", timeout=20,
            env=dict(os.environ, PYTHONPATH=str(root), PYTHONUTF8="1"),
        )

    return invoke


def test_success(run, tmp_path):
    arg = "a & b | c"
    result = run(sys.executable, "-B", "-c",
                 "import sys; print(sys.argv[1]); print('진단', file=sys.stderr)", arg)
    assert result.returncode == 0
    assert result.stdout == arg + "\n"
    assert result.stderr == "진단\n"
    assert not (tmp_path / "results/failures").exists()


def test_failure(run, tmp_path):
    command = [sys.executable, "-B", "-c",
               "import sys; print('출력'); print('오류', file=sys.stderr); sys.exit(3)"]
    result = run(*command, options=["--label", "실패 확인"])
    assert result.returncode == 3
    folder = tmp_path / "results/failures/001"
    assert {p.name for p in folder.iterdir()} == {
        "command.txt", "stderr.txt", "stdout_tail.txt", "exit_code.txt",
        "environment.json", "resolution.md",
    }
    assert (folder / "exit_code.txt").read_text().strip() == "3"
    assert (folder / "stderr.txt").read_text("utf-8") == result.stderr == "오류\n"
    assert (folder / "stdout_tail.txt").read_text("utf-8") == result.stdout == "출력\n"
    info = json.loads((folder / "command.txt").read_text("utf-8"))
    assert info["command"] == command
    assert Path(info["cwd"]).samefile(tmp_path)
    assert info["label"] == "실패 확인"
    env = json.loads((folder / "environment.json").read_text("utf-8"))
    assert {"started_at", "python_version", "os", "git_commit", "in_venv"} <= env.keys()
    assert env["in_venv"] == (sys.prefix != sys.base_prefix)
    resolution = (folder / "resolution.md").read_text("utf-8")
    assert [line for line in resolution.splitlines() if line.strip()] == [
        "## AI 제안과의 연관성", "## AI 오류 여부 판정", "## 수정 내용", "## 재실행 결과",
    ]


def test_consecutive_failures_preserve_review(run, tmp_path):
    command = (sys.executable, "-B", "-c", "raise SystemExit(3)")
    base = tmp_path / "results/failures"
    assert run(*command).returncode == 3
    first = base / "001/resolution.md"
    first.write_text("사용자가 작성한 판정", encoding="utf-8")
    before = {p.name: p.read_bytes() for p in first.parent.iterdir()}
    assert run(*command).returncode == 3
    assert {p.name for p in base.iterdir()} == {"001", "002"}
    assert {p.name: p.read_bytes() for p in first.parent.iterdir()} == before
    assert (base / "002/resolution.md").read_bytes() != first.read_bytes()


def test_timeout(run, tmp_path):
    result = run(sys.executable, "-B", "-c", "import time; time.sleep(60)",
                 options=["--timeout", "0.5"])
    assert result.returncode == 124
    folder = tmp_path / "results/failures/001"
    assert (folder / "exit_code.txt").read_text().strip() == "124"
    assert "Timeout" in result.stderr
    assert (folder / "stderr.txt").read_text("utf-8") == result.stderr


def test_missing_executable(run, tmp_path):
    result = run(str(tmp_path / "missing.exe"))
    assert result.returncode == 127
    folder = tmp_path / "results/failures/001"
    assert (folder / "exit_code.txt").read_text().strip() == "127"
    assert "missing.exe" in result.stderr
    assert (folder / "stderr.txt").read_text("utf-8") == result.stderr


def test_streams_and_tail(run, tmp_path):
    result = run(sys.executable, "-B", "-c",
                 r"import sys; sys.stdout.buffer.write(b'x'*90000+b'\xff'); "
                 "sys.stderr.write('y'*100000); sys.exit(3)")
    assert result.returncode == 3
    folder = tmp_path / "results/failures/001"
    assert result.stdout == "x" * 90000 + "\ufffd"
    assert (folder / "stdout_tail.txt").read_text("utf-8") == "x" * 65533 + "\ufffd"
    assert (folder / "stderr.txt").read_text("utf-8") == result.stderr == "y" * 100000
