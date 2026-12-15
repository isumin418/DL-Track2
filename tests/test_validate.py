"""Synthetic CSVs and CLI failure logs are confined to pytest temporary paths."""

import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import schema, validate as v


@pytest.fixture
def sample(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps(dict(precisions=schema.PRECISIONS, repeats=2,
                                     n_input=4, n_gen=2)), encoding="utf-8")
    rows = [
        dict(zip(schema.PERF_COLUMNS, (
            f"{p}-{i}", "test", p, i, 4, 2, 1, 1, 4, 2, 100, 50, schema.STATUS[0], "", "",
        ), strict=True))
        for p in schema.PRECISIONS for i in (1, 2)
    ]
    path = tmp_path / "measurements.csv"

    def write(columns=schema.PERF_COLUMNS):
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        return path, config

    return rows, write


def test_valid(sample):
    rows, write = sample
    for status in schema.STATUS[1:]:
        extra = rows[0].copy()
        extra.update({v.RUN: status, v.STATUS: status, v.REASON: "test",
                      v.REPLACEMENT: rows[0][v.RUN], v.DECODE_S: "", v.SIZE: ""})
        rows.append(extra)
    results = v.validate_perf(*write())
    assert len(results) == 9
    assert all(r.status == "PASS" and r.name and r.message for r in results)


def test_bad_header(sample):
    _, write = sample
    result, = v.validate_perf(*write(schema.PERF_COLUMNS[::-1]))
    assert result.name == v.CHECKS[0] and result.status == "FAIL"


@pytest.mark.parametrize("number,column,value", [
    (2, v.REASON, "unexpected"), (2, v.REPLACEMENT, "unexpected"),
    (2, v.PREFILL_S, ""), (2, v.GENERATED, ""),
    (3, v.PREFILL_TPS, "nan"), (3, v.DECODE_TPS, "inf"),
    (3, v.PREFILL_S, 0), (3, v.DECODE_S, -1), (3, v.PEAK, 0), (3, v.SIZE, 0),
    (4, v.GENERATED, 1), (4, v.INPUT, 5),
    (5, v.INDEX, 0), (5, v.INDEX, 3),
    (6, v.INDEX, "02"), (8, v.VERSION, "other"), (9, v.SIZE, "50.5"),
])
def test_single_violation(sample, number, column, value):
    rows, write = sample
    rows[0][column] = value
    results = v.validate_perf(*write())
    assert [(r.name, r.status) for r in results if r.status != "PASS"] == [
        (v.CHECKS[number - 1], "FAIL")
    ]


@pytest.mark.parametrize("status,reason,replacement,number", [
    ("unknown", "", "", 2),
    (schema.STATUS[1], "", "", 7),
    (schema.STATUS[2], "test", "missing", 7),
    (schema.STATUS[1], "test", "self", 7),
])
def test_extra_run(sample, status, reason, replacement, number):
    rows, write = sample
    rows.append({**rows[0], v.RUN: "self", v.STATUS: status,
                 v.REASON: reason, v.REPLACEMENT: replacement})
    results = v.validate_perf(*write())
    assert [(r.name, r.status) for r in results if r.status != "PASS"] == [
        (v.CHECKS[number - 1], "FAIL")
    ]


def test_insufficient_repeats(sample):
    rows, write = sample
    rows.pop()
    results = v.validate_perf(*write())
    assert [r.name for r in results if r.status == "FAIL"] == [v.CHECKS[4]]


def test_hash(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    paths = [Path(name) for name in ("same", "changed", "missing")]
    for path in paths:
        path.write_bytes(b"abc")
    manifest = v.make_manifest(paths)
    assert manifest == {str(p): hashlib.sha256(b"abc").hexdigest() for p in paths}
    file = tmp_path / "manifest.json"
    file.write_text(json.dumps(manifest), encoding="utf-8")
    paths[1].write_bytes(b"xyz")
    paths[2].unlink()
    monkeypatch.chdir(tmp_path.parent)
    results = v.validate_hash(file)
    assert [r.status for r in results] == ["PASS", "FAIL", "FAIL"]
    assert all(r.message for r in results)


def cli(tmp_path, *args):
    python = [sys.executable, "-B", "-X", "utf8", "-m"]
    return subprocess.run(
        [*python, "scripts.run_logged", "--", *python, "scripts.validate", *args],
        cwd=tmp_path, capture_output=True, encoding="utf-8", timeout=20,
        env=dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1])),
    )


def test_manual_cli(sample, tmp_path):
    rows, write = sample
    rows[0][v.SIZE] = 51
    path, config = write()
    results = v.validate_perf(path, config)
    assert [r.status for r in results] == ["PASS"] * 8 + ["MANUAL"]
    result = cli(tmp_path, "perf", "--csv", path, "--config", config)
    assert result.returncode == 0
    assert "[MANUAL]" in result.stdout and "51" in result.stdout


def test_failed_cli(tmp_path):
    file = tmp_path / "manifest.json"
    file.write_text(json.dumps({"missing": "0" * 64}), encoding="utf-8")
    result = cli(tmp_path, "hash", "--manifest", file)
    assert result.returncode == 1
    assert "[FAIL]" in result.stdout and "missing" in result.stdout
