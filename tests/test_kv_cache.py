"""Hand calculations and synthetic b13304-style traces. No model execution."""

import csv
import hashlib
import json
from pathlib import Path

import pytest

from scripts import kv_cache as kv, schema


# Shape fields copied from the local HF config. Keep tests independent of weights.
MODEL = dict(hidden_size=896, num_attention_heads=14, num_key_value_heads=2,
             num_hidden_layers=24, torch_dtype="bfloat16", use_sliding_window=False)
LAYOUT = kv.layout_from_config(MODEL, "f16")


@pytest.mark.parametrize("length,expected", [
    (0, 0), (1, 12288), (128, 1572864), (512, 6291456),
    (1024, 12582912), (2048, 25165824),
])
def test_hand_calculation(length, expected):
    assert LAYOUT.head_dim == 64 and LAYOUT.kv_heads == 2
    assert LAYOUT.bytes_for(length) == expected


def test_explicit_dimension_and_dtype():
    other = dict(MODEL, head_dim=32, num_key_value_heads=1)
    assert kv.layout_from_config(other, "f32").bytes_per_token == 6144


@pytest.mark.parametrize("change", [
    {"hidden_size": 895}, {"num_key_value_heads": 4}, {"num_key_value_heads": 0},
    {"use_sliding_window": True}, {"num_hidden_layers": True},
])
def test_invalid_geometry(change):
    with pytest.raises(ValueError):
        kv.layout_from_config({**MODEL, **change}, "f16")


def trace(trial, generated=None):
    effective = max(256, trial.requested_ctx)
    mib = {256: 3, 512: 6, 1024: 12, 2048: 24}[effective]
    total = 16 + (generated if generated is not None else trial.predict)
    return f"""0.00.002.001 I print_info: n_head_kv             = 2
0.00.002.002 I print_info: n_embd_head_k         = 64
0.00.002.003 I print_info: n_embd_head_v         = 64
0.00.002.004 I llama_context: n_seq_max             = 1
0.00.002.005 I llama_context: n_ubatch              = 1
0.00.003.123 I llama_kv_cache:        CPU KV buffer size = {mib:8.2f} MiB
0.00.003.124 I llama_kv_cache: size = {mib:7.2f} MiB ({effective:6d} cells,  24 layers,  1/1 seqs), K (f16): {mib/2:7.2f} MiB, V (f16): {mib/2:7.2f} MiB
0.00.005.111 I llama_completion: number of tokens in prompt = 16
0.00.005.112 I generate: n_ctx = {effective}, n_batch = 1, n_predict = {trial.predict}, n_keep = 0
0.00.008.005 D n_past = 16
0.00.009.005 D n_past = {total-1}
0.00.010.003 I common_perf_print:    samplers time = 12.00 ms / {total:5d} tokens
"""


def test_early_stop_does_not_fill_to_target():
    trial = list(kv.plan("D"))[1]
    facts = kv.parse_log(trace(trial, generated=9), trial, LAYOUT)
    row = kv.kv_row("r", "v", trial, LAYOUT, facts)
    assert row[kv.LENGTH] == 24 and row[kv.THEORY] == 294912
    assert row[kv.OBSERVED] is None and facts["generated_tokens"] == 9


def test_no_buffer_is_not_zero():
    trial = next(kv.plan("C"))
    log = "\n".join(line for line in trace(trial).splitlines() if "KV buffer size" not in line)
    facts = kv.parse_log(log, trial, LAYOUT)
    row = kv.kv_row("r", "v", trial, LAYOUT, facts)
    assert row[kv.OBSERVED] is None and row[kv.METHOD] == "reservation_unavailable"


@pytest.mark.parametrize("old,new", [
    ("n_head_kv             = 2", "n_head_kv = 14"),
    ("n_embd_head_k         = 64", "n_embd_head_k = 32"),
    ("n_embd_head_v         = 64", "n_embd_head_v = 128"),
    ("n_past", "missing"), ("n_batch = 1", "n_batch = 2"),
    ("1/1 seqs", "2/2 seqs"), ("CPU KV", "GPU KV"), ("K (f16)", "K (f32)"),
    ("24 layers", "22 layers"), ("n_past = 31", "n_past = 39"),
    ("n_ctx = 256", "n_ctx = 128"), ("n_past = 31", "n_past = 3"),
])
def test_inconsistent_trace(old, new):
    trial = next(kv.plan("C"))
    with pytest.raises(ValueError):
        kv.parse_log(trace(trial).replace(old, new), trial, LAYOUT)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    config = json.loads(kv.CONFIG.read_text(encoding="utf-8-sig"))
    monkeypatch.chdir(tmp_path)
    kv.MODEL_CONFIG.parent.mkdir(parents=True)
    kv.MODEL_CONFIG.write_text(json.dumps(MODEL))
    kv.CONFIG.parent.mkdir()
    config.update(threads=2, experiment_version="dummy-kv")
    kv.CONFIG.write_text(json.dumps(config))
    kv.MANIFEST.parent.mkdir(parents=True)
    engine = Path("bin/llama-test/llama-completion.exe")
    engine.parent.mkdir(parents=True)
    engine.write_bytes(b"stub")
    Path("fake.model").write_bytes(b"dummy")
    kv.MANIFEST.write_text(json.dumps({
        "llama_cpp_tag": "test", "files": [{
            "precision": kv.PRECISION, "path": "fake.model", "bytes": 5,
            "sha256": hashlib.sha256(b"dummy").hexdigest(),
        }],
    }))
    calls = []

    def fake(command, *, timeout):
        import sys
        def value(key):
            return command[command.index(key) + 1]
        ctx = int(value("--ctx-size"))
        predict = int(value("--predict"))
        stage = "C" if predict == 16 else "D"
        assert value("--batch-size") == value("--ubatch-size") == value("--parallel") == "1"
        assert value("--gpu-layers") == "0" and value("--device") == "none"
        assert "--no-context-shift" in command and "--verbose-prompt" in command
        assert value("--verbosity") == "5" and value("--model") == "fake.model"
        calls.append((stage, ctx, predict, Path(value("--file")).read_bytes()))
        print("x" * predict)
        print(trace(kv.Trial(stage, ctx, None, predict)), file=sys.stderr)
        return kv.benchmark.Measurement(0.01, returncode=0, peak_mem_bytes=900000000,
                                        method="windows_peak_wset")

    monkeypatch.setattr(kv.benchmark, "run_process", fake)
    return calls


def test_dry_run(setup, capsys):
    assert kv.main([]) == 0
    out = capsys.readouterr().out
    assert "12288 B/token" in out and out.count("nominal theory=") == 8
    assert not setup and not Path("results/raw").exists()


def test_full_dummy_series(setup):
    path = kv.run_experiments("both", kv.CONFIG, kv.MODEL_CONFIG, kv.MANIFEST, execute=True)
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        schema.validate_columns("kv", reader.fieldnames)
        rows = list(reader)
    assert len(rows) == len(setup) == len({r[kv.RUN] for r in rows}) == 8
    assert [x[1] for x in setup] == [128, 512, 1024, 2048] + [2048] * 4
    assert [x[2] for x in setup] == [16] * 4 + [113, 497, 1009, 2032]
    assert len({x[3] for x in setup}) == 1
    for row in rows:
        schema.validate_row("kv", row)
        folder = Path("results/raw") / row[kv.RUN]
        detail = json.loads((folder / "observation.json").read_text(encoding="utf8"))
        assert detail[kv.benchmark.PEAK] == 900000000
        assert detail[kv.VERSION] == "dummy-kv"
        assert (folder / "stderr.txt").is_file()
    c, d = rows[:4], rows[4:]
    assert [int(r[kv.EFFECTIVE]) for r in c] == [256, 512, 1024, 2048]
    assert [int(r[kv.THEORY]) for r in c] == [3145728, 6291456, 12582912, 25165824]
    assert all(r[kv.OBSERVED] == r[kv.THEORY] and r[kv.LENGTH] == "31" for r in c)
    assert [int(r[kv.LENGTH]) for r in d] == [128, 512, 1024, 2047]
    assert [int(r[kv.THEORY]) for r in d] == [1572864, 6291456, 12582912, 25153536]
    assert all(r[kv.OBSERVED] == "" and r[kv.METHOD] == "usage_unavailable" for r in d)
    assert detail["target_len"] == 2048 and detail["target_reached"] is False
    print("Dummy C effective", [r[kv.EFFECTIVE] for r in c], "D actual", [r[kv.LENGTH] for r in d])
