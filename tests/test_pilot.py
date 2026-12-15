"""No real executable or model is used in these tests."""

import hashlib
import json
from pathlib import Path
import sys

import pytest

from scripts import pilot


@pytest.fixture
def setup(tmp_path, monkeypatch):
    cfg = pilot.CONFIG.read_bytes()
    monkeypatch.chdir(tmp_path)
    pilot.CONFIG.parent.mkdir()
    pilot.CONFIG.write_bytes(cfg)
    engine = Path("bin/llama-test/llama-completion.exe")
    engine.parent.mkdir(parents=True)
    engine.write_bytes(b"fake")
    model = Path("dummy.gguf")
    model.write_bytes(b"test")
    pilot.MANIFEST.parent.mkdir(parents=True)
    pilot.MANIFEST.write_text(json.dumps({
        "llama_cpp_tag": "test", "files": [{
            "precision": pilot.PRECISION, "path": str(model), "bytes": 4,
            "sha256": hashlib.sha256(b"test").hexdigest(),
        }],
    }))
    calls = []

    def fake(command, *, timeout):
        calls.append(command)
        assert timeout == 180
        assert Path(command[command.index("--file") + 1]).is_file()
        print("generated text")
        print("timing log", file=sys.stderr)
        return pilot.benchmark.Measurement(0.01, peak_mem_bytes=100, returncode=0)

    monkeypatch.setattr(pilot.benchmark, "run_process", fake)
    return calls


def test_preview(setup, capsys):
    assert pilot.main([]) == 0
    assert "DRY RUN" in capsys.readouterr().out
    assert not setup and not pilot.RAW.exists()


def test_two_isolated_runs(setup):
    for _ in range(2):
        assert pilot.main(["--execute"]) == 0
    runs = list(pilot.RAW.iterdir())
    assert len(runs) == len(setup) == 2
    for folder in runs:
        meta = json.loads((folder / "run.json").read_text("utf-8"))
        assert meta["run_id"] == folder.name and meta["include_in_aggregate"] is False
        command = meta["command"]
        assert command in setup and "--perf" in command
        assert command[command.index("--gpu-layers") + 1] == "0"
        assert command[command.index("--device") + 1] == "none"
        assert "--no-kv-offload" in command and "--no-op-offload" in command
        for name in ("prompt.txt", "experiment.json"):
            assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == meta["sha256"][name]
        assert (folder / "stdout.txt").read_text().strip() == "generated text"
        assert (folder / "stderr.txt").read_text().strip() == "timing log"
        assert json.loads((folder / "measurement.json").read_text())["peak_mem_bytes"] == 100


def test_reject_changed_file(setup):
    Path("dummy.gguf").write_bytes(b"edit")
    assert pilot.main(["--execute"]) == 1
    assert not setup and not pilot.RAW.exists()
