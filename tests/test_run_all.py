"""No model, conversion or benchmark subprocess may be started by these tests."""

import json
from pathlib import Path

import pytest

import run_all as runner


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner.CONFIG.parent.mkdir()
    runner.CONFIG.write_text(json.dumps({"threads": None, "cpu_only": True}))
    monkeypatch.setattr(runner.run_logged, "main", lambda *_: pytest.fail("unexpected subprocess"))


@pytest.mark.parametrize("stage", runner.STAGES)
def test_each_preview(stage, capsys):
    assert runner.main(["--stage", stage, "--dry-run"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("DRY RUN")
    assert {l.split()[0] for l in lines if l.startswith("[")} == {f"[{stage}]"}
    assert not Path("results").exists()


def test_full_preview_and_optional_step(capsys):
    for flags in ([], ["--with-sd"]):
        assert runner.main(["--dry-run", *flags]) == 0
        output = capsys.readouterr().out
        order = list(dict.fromkeys(line.split("]")[0][1:] for line in output.splitlines()
                                   if line.startswith("[")))
        expected = list(runner.STAGES)
        if flags:
            expected.insert(expected.index("analyze"), "sd")
        assert order == expected
        assert "pending module: scripts/analyze.py" in output
        assert ("scripts/sd_benchmark.py" in output) == bool(flags)
        assert "threads not fixed" in output and "missing questions" in output
        assert not Path("results").exists()


def test_sweep_and_kv(capsys):
    runner.main(["--dry-run"])
    lines = capsys.readouterr().out.splitlines()
    assert [json.loads(line.split(" ", 2)[2])[1] for line in lines
            if line.startswith("[threads]")] == ["1", "2", "4", "8"]
    assert any(line.startswith("[kv]") and '"both"' in line for line in lines)


def test_existing_manifest_is_reused_without_hashing_in_preview(capsys):
    runner.MANIFEST.parent.mkdir(parents=True)
    runner.MANIFEST.write_bytes(b"untouched")
    runner.main(["--stage", "convert", "--dry-run"])
    assert "verify-existing" in capsys.readouterr().out
    assert runner.MANIFEST.read_bytes() == b"untouched"
    assert list(runner.MANIFEST.parent.iterdir()) == [runner.MANIFEST]


def test_incomplete_setup_stops_before_work():
    assert runner.main([]) == 1
    assert not Path("results").exists()


def test_validate_snapshot_mismatch(tmp_path, capsys):
    (tmp_path / "experiment.json").write_text('{"threads": 2}')
    runner.main(["--dry-run", "--stage", "validate", "--input-dir", str(tmp_path)])
    assert "input configuration differs" in capsys.readouterr().out


def test_stage_exit_code_stops_next_step(monkeypatch):
    calls = []

    def fake(argv):
        calls.append(argv)
        return 3

    monkeypatch.setattr(runner.run_logged, "main", fake)
    steps = [("threads", "pilot", []), ("benchmark", "benchmark", [])]
    assert runner.execute(steps, Path("temporary"), {}) == 3
    assert len(calls) == 1 and "scripts.pilot" in calls[0]


def test_does_not_mix_or_overwrite_results(tmp_path):
    folder = Path("results/processed/perf-example")
    folder.mkdir(parents=True)
    path = folder / "measurements.csv"
    path.write_bytes(b"synthetic")
    runner._copy_result(f"noise\n{path}\n", tmp_path, path.name)
    with pytest.raises(FileExistsError):
        runner._copy_result(str(path), tmp_path, path.name)
    with pytest.raises(ValueError):
        runner._copy_result(f"{path}\n{path}", tmp_path, path.name)
    assert (tmp_path / path.name).read_bytes() == b"synthetic"
