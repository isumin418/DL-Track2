"""Dummy processes and a saved pilot excerpt only. No model invocation."""

import json
import os
from pathlib import Path
import sys
from threading import Event
from types import SimpleNamespace

import pytest

from scripts import benchmark as bench
from scripts.schema import MIB


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def dummy(code, *args):
    return [sys.executable, "-B", "-X", "utf8", "-c", code, *args]


ALLOCATE = """
import json, os, psutil, sys, time
p = psutil.Process()
n = int(sys.argv[1])
block = bytearray(n)
block[::4096] = bytes([1]) * (n // 4096)
info = p.memory_info()
time.sleep(0.25)
del block
print(json.dumps([os.getpid(), getattr(info, 'peak_wset', info.rss), p.memory_info().rss]))
print("dummy stderr", file=sys.stderr)
time.sleep(0.15)
"""


def test_child_peak_and_release(capsys):
    measurements = []
    for size in (0, 64 * MIB):
        result = bench.run_process(dummy(ALLOCATE, str(size)), timeout=15)
        output = capsys.readouterr()
        pid, self_peak, released = json.loads(output.out)
        assert "dummy stderr" in output.err
        assert result.returncode == 0 and result.error is None
        assert result.pid == pid != os.getpid()
        assert result.samples > 0
        assert result.interval_s == 0.01
        assert abs(result.peak_mem_bytes - self_peak) < 8 * MIB
        if os.name == "nt":
            assert result.method == "windows_peak_wset"
            if size:
                assert result.peak_mem_bytes - released > size * 0.8
        measurements.append(result)
    baseline, loaded = measurements
    assert loaded.pid != baseline.pid
    delta = loaded.peak_mem_bytes - baseline.peak_mem_bytes
    assert 56 * MIB < delta < 72 * MIB
    assert not Path("results").exists()


def test_native_pid_and_rss_fallback(monkeypatch):
    done = Event()
    readings = iter((100, 500, 25))

    def memory_info():
        rss = next(readings)
        if rss == 25:
            done.set()
        return SimpleNamespace(rss=rss)

    monkeypatch.setattr(bench.psutil, "Process",
                        lambda pid: SimpleNamespace(pid=pid, memory_info=memory_info))
    result = bench.Measurement(0.001)
    bench._observe(result, 42, done, False)
    assert result.pid == result.launcher_pid == 42
    assert result.method == "sampled_rss"
    assert result.peak_mem_bytes == 500 and result.samples == 3


def test_windows_peak_survives_short_spike(monkeypatch):
    done = Event()

    def memory_info():
        done.set()
        return SimpleNamespace(rss=10, peak_wset=900)

    monkeypatch.setattr(bench.psutil, "Process",
                        lambda pid: SimpleNamespace(pid=pid, memory_info=memory_info))
    result = bench.Measurement(0.01)
    bench._observe(result, 42, done, False)
    assert result.peak_mem_bytes == 900
    assert result.method == "windows_peak_wset"


def test_missing_observation_is_not_zero(monkeypatch, capsys):
    monkeypatch.setattr(bench, "_observe", lambda *args: None)
    assert bench.main(["--", *dummy("pass")]) == 1
    report = json.loads(capsys.readouterr().err)
    assert report["returncode"] == 0 and report["error"]
    assert report["peak_mem_bytes"] is None


@pytest.mark.parametrize("interval", [0, -1, float("inf"), float("nan")])
def test_invalid_interval(interval):
    with pytest.raises(ValueError):
        bench.run_process(dummy("pass"), interval_s=interval)


@pytest.mark.parametrize("code,expected", [
    ("raise SystemExit(3)", 3),
    ("import time; time.sleep(60)", 124),
])
def test_failure_preserved(code, expected):
    result = bench.run_process(dummy(code), timeout=0.5 if expected == 124 else 15)
    assert result.returncode == expected
    assert (Path("results/failures/001/exit_code.txt").read_text().strip()
            == str(expected))


def test_missing_executable(tmp_path):
    result = bench.run_process([tmp_path / "missing.exe"])
    assert result.returncode == 127
    assert result.pid is None and result.peak_mem_bytes is None
    assert result.error and result.samples == 0


# Synthetic b13304 format examples. These are not model measurements.
SAMPLE = "common_perf_print:    samplers time =       1.20 ms /     5 tokens"
PROMPT = "common_perf_print: prompt eval time =      16.00 ms /     8 tokens (    2.00 ms per token,   500.00 tokens per second)"
DECODE = "common_perf_print:        eval time =     100.00 ms /     4 runs   (   25.00 ms per token,    40.00 tokens per second)"
LOG = "\r\n".join([
    "common_perf_print:        load time =      32.00 ms", SAMPLE, PROMPT, DECODE,
    "common_perf_print:       total time =     148.00 ms /    12 tokens",
])


def test_log_only_no_child(tmp_path, capsys, monkeypatch):
    path = tmp_path / "stderr.txt"
    path.write_bytes(LOG.encode())
    monkeypatch.setattr(bench, "run_process", lambda *a, **k: pytest.fail("child launched"))
    assert bench.main(["--parse-log", str(path)]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "input_tokens": 8, "decode_runs": 4, "sampled_tokens": 5,
        "gen_tokens": None,
        "prefill_s": 0.016, "decode_s": 0.1, "prefill_tps": 500.0, "decode_tps": 40.0,
    }
    assert path.read_bytes() == LOG.encode()


def test_no_inferred_generation_count():
    log = (PROMPT + "\n" + DECODE).replace("common_perf_print", "llama_perf_context_print")
    result = bench.parse_timings(log)
    assert result.sampled_tokens is None and result.decode_runs == 4


@pytest.mark.parametrize("text", [
    "", PROMPT, DECODE, LOG + "\n" + LOG, LOG.replace("4 runs", "4 tokens"),
    LOG.replace("16.00 ms", "0.00 ms"), LOG.replace("40.00 tokens", "nan tokens"),
    LOG.replace("4 runs", "0 runs"), LOG.replace("100.00 ms", "-100.00 ms"),
    LOG.replace("common_perf_print:", ""), LOG.replace("5 tokens", "5 runs"),
])
def test_malformed_or_ambiguous_timings(text):
    with pytest.raises(ValueError):
        bench.parse_timings(text)


# Extracted from pilot-u5b-c0e0e8aa95df45788d3b2a39da7bc655/stderr.txt.
PILOT = Path(__file__).parent / "fixtures" / "u5b_b13304_q8_0.txt"


def test_real_completion_timings():
    t = bench.parse_timings(PILOT.read_text(encoding="utf-8"))
    assert (t.input_tokens, t.sampled_tokens, t.gen_tokens, t.decode_runs) == (256, 384, 128, 127)
    assert (t.prefill_s, t.decode_s) == (0.62069, 1.60904)
    assert (t.prefill_tps, t.decode_tps) == (412.44, 78.93)
    assert round(t.input_tokens / t.prefill_s, 2) == t.prefill_tps
    assert round(t.decode_runs / t.decode_s, 2) == t.decode_tps


def test_requested_length_cannot_override_observations():
    log = PILOT.read_text(encoding="utf-8")
    assert bench.parse_timings(log.replace("n_predict = 128", "n_predict = 256")).gen_tokens == 128
    assert bench.parse_timings(log.replace("384 tokens", "383 tokens")).gen_tokens is None
    assert bench.parse_timings(log.replace("llama_completion:", "other:")).gen_tokens is None
