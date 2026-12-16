"""Aggregate one experiment from U5–U7 CSVs and immutable per-run evidence."""

import argparse
import csv
from dataclasses import asdict, dataclass, field
from html import escape
import json
from pathlib import Path
import statistics
import sys

from . import benchmark, evaluate as ev, kv_cache as kv, schema, validate as v

BASE = schema.PRECISIONS[0]
FILES = {"perf": "measurements.csv", "pred": "predictions.csv", "kv": "kv_cache.csv"}
CONFIG = "experiment.json"


@dataclass
class Inputs:
    digests: dict
    resources: dict = field(default_factory=dict)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_rows(path, kind, version, seen):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        schema.validate_columns(kind, reader.fieldnames or [])
        for row in reader:
            schema.validate_row(kind, row)
            rid = row[v.RUN]
            if row[v.VERSION] != version:
                raise ValueError(f"{rid}: experiment_version mismatch")
            if rid in seen or rid in (".", "..") or Path(rid).name != rid:
                raise ValueError(f"Duplicate or invalid run_id: {rid}")
            seen.add(rid)
            yield row


def evidence(folder, row, cfg, hashes, stage, precision):
    """Verify saved inputs once per path, including shared GGUF and engine."""
    meta = read_json(folder / "run.json")
    if (meta[v.RUN] != row[v.RUN] or meta[v.VERSION] != cfg[v.VERSION]
            or meta[v.PRECISION] != precision or meta["threads"] != cfg["threads"]
            or meta.get("stage") != stage or read_json(folder / CONFIG) != cfg):
        raise ValueError(f"{folder}: stage or settings mismatch")
    expected = meta["sha256"]
    local = {CONFIG, "prompt.txt"}
    if (not local.issubset(expected) or len(expected) < 4
            or sum(Path(k).suffix.lower() == ".gguf" for k in expected) != 1):
        raise ValueError(f"{folder}: incomplete input hashes")
    engine = [k for k in expected if k not in local and Path(k).suffix.lower() not in (".gguf", ".json")]
    if len(engine) != 1:
        raise ValueError(f"{folder}: ambiguous engine")
    for name, digest in expected.items():
        path = folder / name if name in local else Path(name)
        if str(path) not in hashes.digests:
            hashes.digests.update(v.make_manifest([path]))
        if hashes.digests[str(path)] != digest:
            raise ValueError(f"{path}: sha256 mismatch")
        if name not in local:
            role = precision if path.suffix.lower() == ".gguf" else (
                "engine" if name == engine[0] else "model_config")
            if hashes.resources.setdefault(role, digest) != digest:
                raise ValueError(f"{folder}: inconsistent {role}")
        if stage == "measurement" and path.suffix.lower() == ".gguf":
            if path.stat().st_size != int(row[v.SIZE]):
                raise ValueError(f"{folder}: GGUF byte count mismatch")
    return meta


def performance(rows, raw, cfg, hashes):
    groups = {p: [] for p in schema.PRECISIONS}
    methods, prompts = set(), set()
    for row in rows:
        if row[v.STATUS] != v.OK:
            continue
        folder = raw / row[v.RUN]
        p = row[v.PRECISION]
        meta = evidence(folder, row, cfg, hashes, "measurement", p)
        outcome = read_json(folder / "outcome.json")
        measurement = read_json(folder / "measurement.json")
        timing = asdict(benchmark.parse_timings((folder / "stderr.txt").read_text(encoding="utf-8")))
        for key in (v.INPUT, v.GENERATED, v.PREFILL_S, v.DECODE_S, v.PREFILL_TPS, v.DECODE_TPS):
            if timing[key] != float(row[key]):
                raise ValueError(f"{folder}: {key} mismatch")
        if (outcome["include_in_aggregate"] is not True or outcome[v.STATUS] != v.OK
                or meta[v.INDEX] != int(row[v.INDEX])
                or measurement[v.PEAK] != int(row[v.PEAK])):
            raise ValueError(f"{folder}: invalid measurement")
        methods.add(measurement["method"])
        prompts.add(meta["sha256"]["prompt.txt"])
        groups[p].append(row)
    if len(prompts) != 1 or len(methods) != 1 or not all(methods):
        raise ValueError("Inconsistent performance prompt or memory method")
    result = {}
    for p, group in groups.items():
        size = int(group[0][v.SIZE])
        peaks = [int(r[v.PEAK]) for r in group]
        item = {v.VERSION: cfg[v.VERSION], v.PRECISION: p, "runs": len(group),
                v.SIZE: size, "file_MB": size / schema.MB,
                "bits_per_weight": size * 8 / cfg["unique_parameters"],
                "peak_method": next(iter(methods)), "peak_max_MB": max(peaks) / schema.MB,
                "peak_mean_MB": statistics.mean(peaks) / schema.MB,
                "peak_sd_MB": statistics.stdev(peaks) / schema.MB}
        for key in (v.PREFILL_TPS, v.DECODE_TPS):
            values = [float(r[key]) for r in group]
            item[key + "_mean"] = statistics.mean(values)
            item[key + "_sd"] = statistics.stdev(values)
        result[p] = item
    base = result[BASE]
    for item in result.values():
        item["compression"] = base[v.SIZE] / item[v.SIZE]
        item["reduction_pct"] = 100 * (1 - item[v.SIZE] / base[v.SIZE])
        for key in (v.PREFILL_TPS, v.DECODE_TPS):
            item[key + "_ratio"] = item[key + "_mean"] / base[key + "_mean"]
    return result


def accuracy(rows, raw, cfg, hashes):
    table = ev.answer_table(cfg["evaluation"]["answer_formats"])
    answers, questions = {}, {}
    for row in rows:
        p, q = row[v.PRECISION], row[ev.QID]
        folder = raw / row[v.RUN]
        meta = evidence(folder, row, cfg, hashes, "accuracy", p)
        identity = row[ev.ANSWER], meta["sha256"]["prompt.txt"]
        if (p, q) in answers or questions.setdefault(q, identity) != identity:
            raise ValueError(f"{q}: duplicate or inconsistent question")
        with (folder / "stdout.txt").open(encoding="utf-8", newline="") as stream:
            score = ev.score_response(stream.read(), row[ev.ANSWER], table, completion=True)
        if any(row[k] != ("" if x is None else str(x)) for k, x in score.items()):
            raise ValueError(f"{folder}: inconsistent score")
        answers[p, q] = {**row, **score}
    count = len(schema.QUESTION_CATEGORIES) * schema.QUESTIONS_PER_CATEGORY
    if len(questions) != count or len(answers) != count * len(schema.PRECISIONS):
        raise ValueError("Incomplete question set")
    totals = ev.summarize(list(answers.values()))
    changes = []
    for p, stats in totals.items():
        stats.update(correct_to_wrong=0, wrong_to_correct=0)
        if p == BASE:
            continue
        for q in questions:
            a, b = answers[BASE, q], answers[p, q]
            direction = "unchanged_verdict"
            if a[ev.VERDICT] != b[ev.VERDICT]:
                direction = "correct_to_wrong" if a[ev.VERDICT] else "wrong_to_correct"
                stats[direction] += 1
            changes.append({v.VERSION: cfg[v.VERSION], v.PRECISION: p, ev.QID: q,
                            ev.ANSWER: b[ev.ANSWER], "baseline": a[ev.EXTRACTED],
                            ev.EXTRACTED: b[ev.EXTRACTED], "transition": direction,
                            "baseline_format_error": a[ev.FORMAT_ERROR],
                            ev.FORMAT_ERROR: b[ev.FORMAT_ERROR]})
    return totals, changes


def cache_points(rows, raw, cfg, hashes):
    trials = list(kv.plan("both"))
    points, layouts, methods = {}, set(), set()
    for row in rows:
        folder = raw / row[v.RUN]
        obs = read_json(folder / "observation.json")
        trial = kv.Trial(**{k: obs[k] for k in asdict(trials[0])})
        if trial not in trials or trial in points:
            raise ValueError(f"{folder}: invalid or duplicate KV trial")
        case = dict(cfg, ctx=trial.requested_ctx, n_input=kv.PROMPT_TOKENS, n_gen=trial.predict)
        meta = evidence(folder, row, case, hashes, None, kv.PRECISION)
        layout = kv.Layout(**meta["layout"])
        layouts.add(layout)
        methods.add(obs["peak_method"])
        expected = kv.kv_row(row[v.RUN], cfg[v.VERSION], trial, layout, obs)
        if (layout.dtype != cfg["kv_dtype"] or obs[v.PEAK] <= 0
                or any(meta[k] != x for k, x in asdict(trial).items())
                or any(obs[k] != x or row[k] != ("" if x is None else str(x))
                       for k, x in expected.items())):
            raise ValueError(f"{folder}: inconsistent KV observation")
        measured = expected[kv.OBSERVED]
        points[trial] = {**expected, "experiment": trial.experiment, "target_len": trial.target_len,
                         "theory_MiB": expected[kv.THEORY] / schema.MIB,
                         "observed_MiB": None if measured is None else measured / schema.MIB,
                         v.PEAK: obs[v.PEAK], "peak_method": obs["peak_method"]}
    if len(points) != len(trials) or len(layouts) != 1 or len(methods) != 1:
        raise ValueError("Incomplete or inconsistent KV series")
    first = {}
    for trial in trials:
        point = points[trial]
        start = first.setdefault(trial.experiment, point[v.PEAK])
        point["peak_delta_MiB"] = (point[v.PEAK] - start) / schema.MIB
    return [points[t] for t in trials]


def aggregate(source, raw):
    config = source / CONFIG
    cfg = read_json(config)
    if (set(cfg["precisions"]) != set(schema.PRECISIONS) or cfg["repeats"] < 2
            or cfg["cpu_only"] is not True or cfg["unique_parameters"] <= 0):
        raise ValueError("Invalid experiment settings")
    paths = {key: source / name for key, name in FILES.items()}
    hashes = Inputs(v.make_manifest([config, *paths.values()]))
    for check in v.validate_perf(paths["perf"], config):
        if check.status != "PASS":
            raise ValueError(f"{check.name}: {check.message}")
    seen = set()
    data = {k: list(read_rows(path, k, cfg[v.VERSION], seen)) for k, path in paths.items()}
    summary = performance(data["perf"], raw, cfg, hashes)
    scores, changes = accuracy(data["pred"], raw, cfg, hashes)
    for p in summary:
        summary[p].update(scores[p])
    points = cache_points(data["kv"], raw, cfg, hashes)
    return {"config": cfg, "summary": list(summary.values()), "transitions": changes,
            "kv": points, "sha256": hashes.digests,
            "excluded": [r for r in data["perf"] if r[v.STATUS] != v.OK]}


def speed(item, key):
    return f"{item[key + '_mean']:.2f} ± {item[key + '_sd']:.2f}"


def table(data):
    cfg = data["config"]
    model = cfg["model_id"].split("/")[-1]
    lines = [f"## {cfg[v.VERSION]} · CPU {cfg['threads']}스레드", "",
             "| 모델 | 정밀도 | 파일 크기(MB) | 최대 메모리(MB) | 생성 속도(token/s) | 정확도 | 비고 |",
             "|---|---|---:|---:|---:|---:|---|"]
    for r, note in zip(data["summary"], ("기준선", "INT8 계열", "INT4 계열, 혼합 정밀도")):
        lines.append(
            f"| {model} | {r[v.PRECISION].upper()} | {r['file_MB']:.2f} | {r['peak_max_MB']:.2f} "
            f"| {speed(r, v.DECODE_TPS)} | {r['correct']}/{r['total']} ({r['accuracy_pct']:.2f}%) "
            f"| {note} · {r['bits_per_weight']:.2f} bits/weight · prefill {speed(r, v.PREFILL_TPS)} token/s |")
    lines += ["", f"속도는 {cfg['repeats']}회 평균 ± 표본표준편차이며 메모리는 실행별 피크의 최댓값이다.",
              "Q4_K_M은 혼합 정밀도다. MB는 10⁶ B다.", "",
              "| 정밀도 | 압축 배수 | 생성 속도 배수 | 형식 오류 | F32 유효 답안 일치 | 정답→오답 | 오답→정답 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for r in data["summary"][1:]:
        lines.append(f"| {r[v.PRECISION].upper()} | {r['compression']:.2f} | "
                     f"{r[v.DECODE_TPS + '_ratio']:.2f} | {r['format_errors']} | "
                     f"{r['baseline_matches']}/{r['total']} | {r['correct_to_wrong']} | "
                     f"{r['wrong_to_correct']} |")
    return "\n".join(lines) + "\n"


def chart(title, panels):
    """Two horizontal bar panels, each scaled from zero including negative deltas."""
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="394" viewBox="0 0 960 394">',
           '<rect width="960" height="394" fill="white"/>',
           '<g font-family="Malgun Gothic, sans-serif" fill="#152f45">']

    def label(x, y, text, size=15):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}">{escape(str(text))}</text>')

    label(24, 34, title, 22)
    for i, (heading, legend, rows) in enumerate(panels):
        x = 24 + 476 * i
        label(x, 78, heading, 18)
        label(x, 104, legend, 14)
        values = [value for _, series in rows for value, _ in series if value is not None]
        low, high = min(0, *values), max(0, *values)
        scale = 190 / (high - low or 1)
        zero = x + 96 - low * scale
        svg.append(f'<path d="M{zero} 120V378" stroke="#a5b7c1"/>')
        for j, (name, series) in enumerate(rows):
            y = 150 + j * (255 // len(rows))
            label(x, y + 5, name)
            for k, (value, display) in enumerate(series):
                center = y + 21 * k - 10 * (len(series) - 1)
                if value is not None:
                    left = zero + min(0, value) * scale
                    color = ("#086e77", "#cc6626")[k]
                    svg.append(f'<rect x="{left}" y="{center-7}" width="{abs(value)*scale}" '
                               f'height="14" fill="{color}"/>')
                label(x + 300, center + 5, display, 14)
    return "\n".join(svg + ["</g></svg>"])


def figures(data):
    panels = []
    for title, key in (("Prefill", v.PREFILL_TPS), ("Decode", v.DECODE_TPS)):
        bars = [(r[v.PRECISION].upper(), [(r[key + "_mean"], speed(r, key))])
                for r in data["summary"]]
        panels.append((title, "평균 ± 표본표준편차", bars))
    yield "speed", chart("처리 속도 · token/s", panels)
    cache, process = [], []
    for stage, key, title in (("C", kv.EFFECTIVE, "C · 실효 용량 (칸)"),
                              ("D", kv.LENGTH, "D · 실제 길이 (토큰)")):
        rows = [r for r in data["kv"] if r["experiment"] == stage]
        bars, deltas = [], []
        for r in rows:
            obs = r["observed_MiB"]
            series = [(r["theory_MiB"], f"{r['theory_MiB']:.3f}")]
            if stage == "C":
                series.append((obs, "미관측" if obs is None else f"{obs:.3f}"))
            bars.append((r[key], series))
            delta = r["peak_delta_MiB"]
            deltas.append((r[key], [(delta, f"{delta:+.3f}")]))
        legend = "위 이론 예약량 · 아래 로그 예약량" if stage == "C" else "이론 사용량 · 직접 사용량 미관측"
        cache.append((title, legend, bars))
        process.append((title, "각 실험의 첫 측정점 기준", deltas))
    yield "kv", chart("KV cache · MiB", cache)
    yield "process", chart("프로세스 피크 메모리 증감 · MiB", process)


def analyze(source, output, raw):
    if output.resolve().is_relative_to(raw.resolve()):
        raise ValueError("Raw directory is read-only")
    summary = output / "summary.json"
    for path in (summary, output / "table.md", output / "summary.csv", output / "transitions.csv",
                 output / "kv_summary.csv", output / "figures"):
        if path.exists():
            raise FileExistsError(path)
    result = aggregate(source, raw)
    output.mkdir(parents=True, exist_ok=True)
    with summary.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    data = read_json(summary)
    for key, name in (("summary", "summary.csv"), ("transitions", "transitions.csv"),
                      ("kv", "kv_summary.csv")):
        rows = data[key]
        with (output / name).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    with (output / "table.md").open("x", encoding="utf-8") as stream:
        stream.write(table(data))
    (output / "figures").mkdir()
    for name, svg in figures(data):
        with (output / "figures" / f"{name}.svg").open("x", encoding="utf-8") as stream:
            stream.write(svg)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, default=Path("results/raw"))
    args = parser.parse_args(argv)
    try:
        print(analyze(args.input_dir, args.output_dir, args.raw_dir))
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
