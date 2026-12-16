import csv
from dataclasses import asdict
import json
from pathlib import Path
from xml.etree import ElementTree

import pytest

from scripts import analyze as a, evaluate as ev, kv_cache as kv, schema, validate as v


def save(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def write_csv(path, kind, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=schema.SCHEMAS[kind])
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    cfg = a.read_json(Path(__file__).resolve().parents[1] / "config/experiment.json")
    monkeypatch.chdir(tmp_path)
    cfg.update(model_id="dummy", model_revision="fixture", unique_parameters=100,
               experiment_version="dummy-v1")
    version = cfg[v.VERSION]
    save(Path(a.CONFIG), cfg)
    engine = Path("dummy.bin")
    engine.write_bytes(b"no executable")
    data = {k: [] for k in a.FILES}

    def record(rid, precision, settings, prompt, **extra):
        folder = Path("raw") / rid
        folder.mkdir(parents=True)
        save(folder / a.CONFIG, settings)
        (folder / "prompt.txt").write_bytes(prompt)
        hashes = v.make_manifest([engine, Path(precision + ".gguf")])
        for name in (a.CONFIG, "prompt.txt"):
            path = folder / name
            hashes[name] = v.make_manifest([path])[str(path)]
        save(folder / "run.json", {v.RUN: rid, v.VERSION: version, v.PRECISION: precision,
                                   "threads": cfg["threads"], "sha256": hashes, **extra})
        return folder

    table = ev.answer_table(cfg["evaluation"]["answer_formats"])
    for i, p in enumerate(schema.PRECISIONS):
        size = 400 // (2 ** i)
        Path(p + ".gguf").write_bytes(bytes(size))
        for n in range(1, 6):
            rid = f"perf-{i}-{n}"
            folder = record(rid, p, cfg, b"perf", stage="measurement", **{v.INDEX: n})
            peak = (100 + n) * schema.MB
            save(folder / "measurement.json", {v.PEAK: peak, "method": "dummy"})
            save(folder / "outcome.json", {v.STATUS: v.OK, "include_in_aggregate": True})
            rate = n * (i + 1)
            log = ("llama_completion:\ncommon_perf_print: samplers time = 1.20 ms / 384 tokens\n"
                   "common_perf_print: prompt eval time = 500.00 ms / 256 tokens "
                   "(1.95 ms per token, 512.00 tokens per second)\n"
                   "common_perf_print: eval time = 1000.00 ms / 127 runs "
                   f"(7.87 ms per token, {rate}.00 tokens per second)\n")
            (folder / "stderr.txt").write_text(log, encoding="utf-8")
            data["perf"].append(dict(zip(schema.PERF_COLUMNS, (
                rid, version, p, n, 256, 128, 0.5, 1, 512, rate, peak, size, v.OK, "", ""))))
        for q in range(30):
            rid = f"pred-{i}-{q}"
            folder = record(rid, p, cfg, str(q).encode(), stage="accuracy")
            response = ("BA?", "AB?", "AAA")[i][q] if q < 3 else "A"
            if q == 3:
                response = "A [end of text]"
            (folder / "stdout.txt").write_text(response, encoding="utf-8")
            data["pred"].append({v.RUN: rid, v.VERSION: version, ev.QID: str(q), v.PRECISION: p,
                                 **ev.score_response(response, "A", table, completion=True)})
    data["perf"].append({**data["perf"][0], v.RUN: "retry-needed", v.STATUS: v.EXCLUDED,
                         v.REASON: "length", v.REPLACEMENT: "perf-0-1", v.DECODE_TPS: 900})
    layout = kv.Layout(24, 2, 64, "f16", 2)
    for i, trial in enumerate(kv.plan("both")):
        rid = f"kv-{i}"
        case = dict(cfg, ctx=trial.requested_ctx, n_input=kv.PROMPT_TOKENS, n_gen=trial.predict)
        folder = record(rid, kv.PRECISION, case, b"kv", layout=asdict(layout), **asdict(trial))
        facts = {kv.EFFECTIVE: max(256, trial.requested_ctx),
                 kv.LENGTH: min(2047, trial.target_len or 31),
                 "reserved_buffer_bytes": None if not i else 24 * schema.MIB}
        row = kv.kv_row(rid, version, trial, layout, facts)
        save(folder / "observation.json", {**asdict(trial), **row, **facts,
                                           v.PEAK: (200 - i) * schema.MIB, "peak_method": "dummy"})
        data["kv"].append(row)
    for k, rows in data.items():
        write_csv(Path(a.FILES[k]), k, rows)
    return data


ARGS = ["--input-dir", ".", "--output-dir", "out", "--raw-dir", "raw"]


def test_analysis(experiment):
    assert a.main(ARGS) == 0
    out = Path("out")
    summary = a.read_json(out / "summary.json")
    base, q8, q4 = summary["summary"]
    assert base["runs"] == 5 and len(summary["excluded"]) == 1
    assert base["peak_max_MB"] == 105 and base["peak_mean_MB"] == 103
    assert base["peak_sd_MB"] == pytest.approx(2.5 ** 0.5)
    assert base[v.DECODE_TPS + "_mean"] == 3
    assert base[v.DECODE_TPS + "_sd"] == pytest.approx(2.5 ** 0.5)
    assert q8[v.PREFILL_TPS + "_sd"] == 0
    assert q8["bits_per_weight"] == 16 and q8[v.DECODE_TPS + "_ratio"] == 2
    assert q4["compression"] == 4 and q4["reduction_pct"] == 75
    assert q8["format_errors"] == 1 and q8["baseline_matches"] == 27
    assert q8["correct_to_wrong"] == q8["wrong_to_correct"] == 1
    assert q4["correct"] == 30 and q4["wrong_to_correct"] == 2
    assert len(read_csv(out / "transitions.csv")) == 60
    assert len(read_csv(out / "summary.csv")) == 3
    assert len(read_csv(out / "kv_summary.csv")) == 8
    points = summary["kv"]
    assert points[0]["theory_MiB"] == 3 and points[0]["observed_MiB"] is None
    assert points[3]["observed_MiB"] == 24
    assert points[4]["peak_delta_MiB"] == 0 and points[5]["peak_delta_MiB"] == -1
    assert points[-1]["theory_MiB"] == 2047 * 12288 / schema.MIB
    assert points[-1]["observed_MiB"] is None
    table = (out / "table.md").read_text(encoding="utf-8")
    assert "3.00 ± 1.58" in table and "28/30 (93.33%)" in table
    for name in ("speed", "kv", "process"):
        root = ElementTree.parse(out / "figures" / f"{name}.svg").getroot()
        assert root.tag.endswith("svg")
    assert a.main(ARGS) == 1
    assert a.read_json(out / "summary.json") == summary


@pytest.mark.parametrize("kind,key,value", [
    ("perf", v.VERSION, "pilot"), ("perf", v.DECODE_TPS, 99), ("perf", v.SIZE, 401),
    ("pred", ev.VERDICT, True), ("pred", v.VERSION, "old"), ("pred", ev.QID, "1"),
    ("kv", v.VERSION, "draft"), ("kv", kv.THEORY, 1), ("kv", v.RUN, "kv-1"),
])
def test_reject_bad_csv(experiment, kind, key, value):
    experiment[kind][0][key] = value
    write_csv(Path(a.FILES[kind]), kind, experiment[kind])
    assert a.main(ARGS) == 1
    assert not Path("out").exists()


@pytest.mark.parametrize("fault", ["warmup", "hash", "missing", "swapped_model"])
def test_reject_bad_evidence(experiment, fault):
    if fault == "warmup":
        path = Path("raw/perf-0-1/run.json")
        save(path, dict(a.read_json(path), stage="warmup"))
    elif fault == "hash":
        Path("dummy.bin").write_bytes(b"changed")
    elif fault == "swapped_model":
        path = Path("raw/pred-0-0/run.json")
        meta = a.read_json(path)
        del meta["sha256"][schema.PRECISIONS[0] + ".gguf"]
        meta["sha256"].update(v.make_manifest([schema.PRECISIONS[1] + ".gguf"]))
        save(path, meta)
    else:
        write_csv(Path(a.FILES["kv"]), "kv", experiment["kv"][:-1])
    assert a.main(ARGS) == 1
    assert not Path("out").exists()
