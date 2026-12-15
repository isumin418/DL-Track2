"""Synthetic rows only. No model or measured results are required."""

import json
from pathlib import Path

import pytest

from scripts.schema import (
    KV_COLUMNS, PERF_COLUMNS, PRED_COLUMNS, PRECISIONS, STATUS,
    validate_columns, validate_row,
)


@pytest.mark.parametrize("name,columns", [
    ("perf", PERF_COLUMNS), ("pred", PRED_COLUMNS), ("kv", KV_COLUMNS),
])
def test_header(name, columns):
    validate_columns(name, list(columns))
    swapped = list(columns)
    swapped[0], swapped[1] = swapped[1], swapped[0]
    with pytest.raises(ValueError):
        validate_columns(name, swapped)
    for bad in (columns[:-1], columns + ("extra",), columns[::-1],
                columns[:-1] + columns[:1]):
        with pytest.raises(ValueError):
            validate_columns(name, bad)


def test_unknown_schema():
    with pytest.raises(ValueError):
        validate_columns("other", ())
    with pytest.raises(ValueError):
        validate_row("other", {})


PERF = dict(zip(PERF_COLUMNS, (
    "test", "test-version", PRECISIONS[0], 1, 4, 2, 0.5, 1, 8, 2, 100, 50, STATUS[0], "", "",
), strict=True))
PRED = dict(zip(PRED_COLUMNS, (
    "test", "test-version", "q", PRECISIONS[1], "(A)", "A", "A", True, False,
), strict=True))
KV = dict(zip(KV_COLUMNS, (
    "test", "test-version", 128, 256, 120, 1024, 1024, "test",
), strict=True))


@pytest.mark.parametrize("name,row", [("perf", PERF), ("pred", PRED), ("kv", KV)])
@pytest.mark.parametrize("key", ["run_id", "experiment_version"])
@pytest.mark.parametrize("empty", ["", "  ", None])
def test_missing_run_identity(name, row, key, empty):
    with pytest.raises(ValueError):
        validate_row(name, {**row, key: empty})


def test_ok_rejects_replacement():
    with pytest.raises(ValueError, match="replacement_run_id"):
        validate_row("perf", dict(PERF, replacement_run_id="retry"))


@pytest.mark.parametrize("name,row", [("perf", PERF), ("pred", PRED), ("kv", KV)])
def test_row(name, row):
    validate_row(name, row)
    validate_row(name, {k: str(v) for k, v in reversed(row.items())})
    with pytest.raises(ValueError):
        validate_row(name, dict(list(row.items())[1:]))
    with pytest.raises(ValueError):
        validate_row(name, dict(row, extra=1))


@pytest.mark.parametrize("status", STATUS[1:])
def test_partial_run(status):
    row = dict(PERF, status=status, decode_s=None, decode_tps="")
    with pytest.raises(ValueError):
        validate_row("perf", row)
    row["exclude_reason"] = "test interruption"
    validate_row("perf", row)
    validate_row("perf", dict(row, replacement_run_id="retry"))


def test_missing_values():
    validate_row("pred", dict(PRED, raw_response="", extracted=None,
                              verdict=False, format_error=True))
    validate_row("kv", dict(KV, observed_bytes=None, observe_method=""))


@pytest.mark.parametrize("name,row", [
    ("perf", dict(PERF, precision="unknown")),
    ("perf", dict(PERF, status="unknown")),
    ("perf", dict(PERF, exclude_reason="unexpected")),
    ("perf", dict(PERF, gen_tokens=None)),
    ("perf", dict(PERF, input_tokens=1.5)),
    ("perf", dict(PERF, decode_s=0)),
    ("perf", dict(PERF, prefill_tps="nan")),
    ("pred", dict(PRED, precision="unknown")),
    ("pred", dict(PRED, correct_answer="E")),
    ("pred", dict(PRED, format_error=True)),
    ("pred", dict(PRED, raw_response="")),
    ("kv", dict(KV, actual_len=257)),
    ("kv", dict(KV, observed_bytes=-1)),
    ("kv", dict(KV, observe_method="")),
])
def test_invalid_values(name, row):
    with pytest.raises(ValueError):
        validate_row(name, row)


def test_main_config():
    path = Path(__file__).resolve().parents[1] / "config" / "experiment.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    assert config["precisions"] == list(PRECISIONS)
    assert config["cpu_only"] is True
    assert config["threads"] == 8
    assert config["model_revision"] == "7ae557604adf67be50417f59c2c2f167def9a775"
    assert config["unique_parameters"] == 494032768
    assert config["experiment_version"] == "v1-main"
