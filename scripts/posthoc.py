"""Read-only sensitivity analysis of the submitted run. No inference or regrading in place."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, variance

from . import evaluate as e, schema as s, validate as v


def rows(path, kind, version):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        s.validate_columns(kind, reader.fieldnames)
        for row in reader:
            s.validate_row(kind, row)
            if row[v.VERSION] != version:
                raise ValueError("mixed versions")
            yield row


def student_p(t, df):
    """Two-sided tail via Simpson quadrature of the Student density from 0 to |t|."""
    c = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))
    n = 4096
    h = abs(t) / n
    area = sum((1 if i in (0, n) else 4 if i % 2 else 2)
               * (1 + (i*h)**2 / df) ** (-(df+1)/2) for i in range(n+1))
    return 1 - 2*c*h*area/3


def analyze(folder):
    cfg = json.loads((folder / "experiment.json").read_text(encoding="utf-8-sig"))
    predictions = list(rows(folder / "predictions.csv", "pred", cfg[v.VERSION]))
    perf = list(rows(folder / "measurements.csv", "perf", cfg[v.VERSION]))
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8-sig"))
    if summary["config"] != cfg:
        raise ValueError("configuration mismatch")
    rates = {}
    output = {}
    capacity = 8533e6 * 8 * 16 / 8
    for p in s.PRECISIONS:
        group = [r for r in predictions if r[v.PRECISION] == p]
        runs = [r for r in perf if r[v.PRECISION] == p and r[v.STATUS] == v.OK]
        runs.sort(key=lambda r: int(r[v.INDEX]))
        if (len(group) != 30 or len({r[e.QID] for r in group}) != 30 or
                [int(r[v.INDEX]) for r in runs] != list(range(1, cfg["repeats"]+1))):
            raise ValueError("incomplete or duplicate observations")
        rate = rates[p] = [float(r[v.DECODE_TPS]) for r in runs]
        size, = {int(r[v.SIZE]) for r in runs}
        gap = max(int(r[v.PEAK]) for r in runs) - size
        proxy = size * mean(rate)
        first = [r[e.RAW].lstrip()[:1] for r in group]
        strict = sum(r[e.VERDICT] == "True" for r in group)
        item, = [x for x in summary["summary"] if x[v.PRECISION] == p]
        if strict != item["correct"] or not math.isclose(mean(rate), item[v.DECODE_TPS + "_mean"]):
            raise ValueError("aggregate mismatch")
        output[p] = dict(strict=strict, first_letter=sum(a == r[e.ANSWER] for a, r in zip(first, group)),
                         valid_initials=sum(a in s.CHOICE_LABELS for a in first),
                         gap_MB=gap/s.MB, kv_to_gap_pct=100*24*s.MIB/gap,
                         proxy_GB_s=proxy/1e9, proxy_to_spec_pct=100*proxy/capacity)
    # This particular version uses five rotating rounds. Compare two assumptions.
    _, q8, q4 = s.PRECISIONS
    a, b = rates[q4], rates[q8]
    n = len(a)
    x, y = variance(a)/n, variance(b)/n
    t = (mean(a)-mean(b))/math.sqrt(x+y)
    df = (x+y)**2/(x*x+y*y)*(n-1)
    delta = [u-w for u, w in zip(a, b)]
    paired = mean(delta)/math.sqrt(variance(delta)/n)
    output["sensitivity"] = dict(delta_tps=delta, welch_t=t, df=df, p=student_p(t, df),
                                 paired_t=paired, paired_p=student_p(paired, n-1))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    print(json.dumps(analyze(parser.parse_args().input_dir), indent=2))
