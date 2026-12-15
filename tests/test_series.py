"""U5c synthetic trials only. Every file and process runs under a temporary cwd."""

import csv
import hashlib
import json
from pathlib import Path
import sys

import pytest

from scripts import benchmark as b, schema


DUMMY = r"""
from pathlib import Path
import sys, time
args = sys.argv[1:]
def option(key):
    return args[args.index(key) + 1]
assert option('--device') == 'none' and option('--gpu-layers') == '0'
assert '--warmup' in args and '--no-kv-offload' in args and '--no-op-offload' in args
assert option('--threads') == option('--threads-batch') == '2'
model = Path(option('--model')).read_text()
prompt = Path(option('--file')).read_text()
assert len(prompt.split()) == 256 and option('--predict') == '128'
print(model)
print('llama_completion: dummy', file=sys.stderr)
print('common_perf_print: samplers time = 1 ms / 384 tokens', file=sys.stderr)
print('common_perf_print: prompt eval time = 512 ms / 256 tokens (2 ms per token, 500 tokens per second)', file=sys.stderr)
print('common_perf_print: eval time = 1270 ms / 127 runs (10 ms per token, 100 tokens per second)', file=sys.stderr)
time.sleep(0.12)
"""


@pytest.fixture
def series(tmp_path, monkeypatch):
    cfg = json.loads(Path("config/experiment.json").read_text(encoding="utf-8-sig"))
    monkeypatch.chdir(tmp_path)
    cfg.update(threads=2, experiment_version="dummy-test", repeats=5, n_input=256, n_gen=128)
    config = Path("config.json")
    config.write_text(json.dumps(cfg))
    entries = []
    for precision in schema.PRECISIONS:
        path = Path(precision + ".dummy")
        path.write_bytes(precision.encode())
        entries.append({b.PRECISION: precision, "path": str(path), "bytes": path.stat().st_size,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    manifest = Path("manifest.json")
    manifest.write_text(json.dumps({"llama_cpp_tag": "dummy", "files": entries}))
    script = Path("dummy engine.py")
    script.write_text(DUMMY, encoding="utf-8")
    return dict(config_path=config, manifest_path=manifest, engine=[sys.executable, "-B", str(script)])


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        schema.validate_columns("perf", reader.fieldnames)
        rows = list(reader)
    for row in rows:
        schema.validate_row("perf", row)
    return rows


def test_full_series_with_dummy_processes(series):
    path, checks = b.run_series(**series, wait_s=0.001)
    assert len(checks) == 9 and all(c.status == "PASS" for c in checks)
    rows = read_rows(path)
    a, q, k = schema.PRECISIONS
    rounds = [(a, q, k), (q, k, a), (k, a, q), (a, q, k), (q, k, a)]
    assert [(int(r[b.INDEX]), r[b.PRECISION]) for r in rows] == [
        (i, p) for i, group in enumerate(rounds, 1) for p in group
    ]
    raw = Path("results/raw")
    meta = {d.name: json.loads((d / "run.json").read_text("utf-8")) for d in raw.iterdir()}
    assert len(meta) == 18
    assert sum(m["wait_s"] > 0 for m in meta.values()) == 4
    warmups = [m for m in meta.values() if m["stage"] == "warmup"]
    assert sorted(m[b.PRECISION] for m in warmups) == sorted(schema.PRECISIONS)
    assert {r[b.RUN] for r in rows} == {key for key, m in meta.items() if m["stage"] == "measurement"}
    for key, m in meta.items():
        folder = raw / key
        outcome = json.loads((folder / "outcome.json").read_text())
        assert outcome["include_in_aggregate"] == (m["stage"] == "measurement")
        assert (folder / "stdout.txt").read_text().strip() == m[b.PRECISION]
        assert (folder / "measurement.json").is_file()
        assert (folder / "experiment.json").read_bytes() == series["config_path"].read_bytes()
        assert len(m["sha256"]) == 4
    for row in rows:
        assert row[b.STATUS] == b.OK and row[b.VERSION] == "dummy-test"
        assert int(row[b.PEAK]) > 0 and int(row[b.SIZE]) == len(row[b.PRECISION])
        assert (row[b.INPUT], row[b.GENERATED]) == ("256", "128")
        assert (float(row[b.PREFILL_S]), float(row[b.DECODE_S])) == (0.512, 1.27)
        assert (float(row[b.PREFILL_TPS]), float(row[b.DECODE_TPS])) == (500, 100)
    print(f"dummy processes={len(meta)}, warmups={len(warmups)}, CSV rows={len(rows)}, checks={len(checks)} PASS")


@pytest.fixture
def fake(monkeypatch):
    outcomes = {}
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        mode = outcomes.get(len(calls))
        result = b.Measurement(0.01, peak_mem_bytes=1234, returncode=0)
        if mode == "exit":
            result.returncode = 3
        elif mode == "missing":
            result.peak_mem_bytes = None
        elif mode != "broken":
            count = 100 if mode == "short" else 128
            print("llama_completion: dummy", file=sys.stderr)
            print(f"common_perf_print: samplers time = 1 ms / {256+count} tokens", file=sys.stderr)
            print("common_perf_print: prompt eval time = 512 ms / 256 tokens (2 ms per token, 500 tokens per second)", file=sys.stderr)
            print(f"common_perf_print: eval time = {10*(count-1)} ms / {count-1} runs (10 ms per token, 100 tokens per second)", file=sys.stderr)
        return result

    monkeypatch.setattr(b, "run_process", run)
    return calls, outcomes


@pytest.mark.parametrize("mode,status", [("short", b.EXCLUDED), ("exit", b.FAILED),
                                         ("broken", b.FAILED), ("missing", b.FAILED)])
def test_replacement_preserves_failed_attempt(series, fake, mode, status):
    calls, outcomes = fake
    outcomes[4] = mode
    path, checks = b.run_series(**series, retries=1)
    rows = read_rows(path)
    assert len(calls) == 19 and len(rows) == 16
    assert all(c.status == "PASS" for c in checks)
    first, retry = rows[:2]
    assert first[b.STATUS] == status and first[b.REASON] and retry[b.STATUS] == b.OK
    assert first[b.REPLACEMENT] == retry[b.RUN] != first[b.RUN]
    assert (first[b.INDEX], first[b.PRECISION]) == (retry[b.INDEX], retry[b.PRECISION])
    if mode == "short":
        assert first[b.GENERATED] == "100"


def test_no_retry_fails_validation_and_rerun_keeps_original(series, fake):
    calls, outcomes = fake
    outcomes[5] = "exit"
    path, checks = b.run_series(**series)
    assert any(c.status == "FAIL" for c in checks)
    assert read_rows(path)[1][b.REPLACEMENT] == ""
    before = {p: p.read_bytes() for p in Path("results").rglob("*") if p.is_file()}
    other, checks = b.run_series(**series)
    assert len(calls) == 36 and other != path and all(c.status == "PASS" for c in checks)
    assert all(p.read_bytes() == content for p, content in before.items())


def test_failed_warmup_stops_measurement(series, fake):
    calls, outcomes = fake
    outcomes[1] = "exit"
    with pytest.raises(ValueError, match="워밍업"):
        b.run_series(**series)
    assert len(calls) == 1
    assert read_rows(next(Path("results/processed").rglob("measurements.csv"))) == []


@pytest.mark.parametrize("field,value", [("threads", None), ("cpu_only", False), ("repeats", 0)])
def test_unconfirmed_conditions_do_not_launch(series, fake, field, value):
    path = series["config_path"]
    cfg = json.loads(path.read_text())
    cfg[field] = value
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError):
        b.run_series(**series)
    assert not fake[0] and not Path("results").exists()


def test_preview_never_launches(series, fake):
    assert b.main(["series", "--config", str(series["config_path"])]) == 0
    assert not fake[0] and not Path("results").exists()


def test_hash_mismatch_before_any_warmup(series, fake):
    path = Path(schema.PRECISIONS[-1] + ".dummy")
    path.write_bytes(b"x" * path.stat().st_size)
    with pytest.raises(ValueError, match="SHA-256"):
        b.run_series(**series)
    assert not fake[0] and not Path("results").exists()


def test_retry_exhausted(series, fake):
    calls, outcomes = fake
    outcomes.update({4: "exit", 5: "short"})
    path, checks = b.run_series(**series, retries=1)
    rows = read_rows(path)
    assert len(calls) == 19 and len(rows) == 16
    assert rows[0][b.REPLACEMENT] == rows[1][b.RUN]
    assert rows[1][b.REPLACEMENT] == ""
    assert [r[b.STATUS] for r in rows[:2]] == [b.FAILED, b.EXCLUDED]
    assert any(c.status == "FAIL" for c in checks)
