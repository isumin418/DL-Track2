"""Experiments C (reserved capacity) and D (used length), preview by default."""

import argparse
import csv
from dataclasses import asdict, dataclass
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import sys
from uuid import uuid4

from . import benchmark, schema, validate

RUN, VERSION, REQUESTED, EFFECTIVE, LENGTH, THEORY, OBSERVED, METHOD = schema.KV_COLUMNS
PRECISION = schema.PRECISIONS[1]
POINTS = (128, 512, 1024, 2048)
PROMPT_TOKENS = 16
MODEL_CONFIG = Path("models/qwen2.5-0.5b-instruct-hf/config.json")
CONFIG = Path("config/experiment.json")
MANIFEST = Path("results/processed/convert_manifest.json")


def _positive_int(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


@dataclass(frozen=True)
class Layout:
    layers: int
    kv_heads: int
    head_dim: int
    dtype: str
    element_bytes: int

    @property
    def bytes_per_token(self):
        return 2 * self.layers * self.kv_heads * self.head_dim * self.element_bytes

    def bytes_for(self, tokens):
        if type(tokens) is not int or tokens < 0:
            raise ValueError("invalid token count")
        return tokens * self.bytes_per_token


def layout_from_config(model, dtype):
    sizes = {"f16": 2, "bf16": 2, "f32": 4}
    if dtype not in sizes or model.get("use_sliding_window") or model.get("use_cache") is False:
        raise ValueError("Unsupported KV dtype or attention configuration")
    layers = _positive_int(model["num_hidden_layers"], "num_hidden_layers")
    heads = _positive_int(model["num_attention_heads"], "num_attention_heads")
    kv = _positive_int(model["num_key_value_heads"], "num_key_value_heads")
    if heads % kv:
        raise ValueError("query heads must be divisible by KV heads")
    if "head_dim" in model:
        dim = _positive_int(model["head_dim"], "head_dim")
    else:
        dim, remainder = divmod(_positive_int(model["hidden_size"], "hidden_size"), heads)
        if remainder:
            raise ValueError("hidden_size not divisible by num_attention_heads")
    return Layout(layers, kv, dim, dtype, sizes[dtype])


@dataclass(frozen=True)
class Trial:
    experiment: str
    requested_ctx: int
    target_len: int | None
    predict: int


def plan(experiment):
    if experiment not in ("C", "D", "both"):
        raise ValueError("Unknown experiment")
    if experiment in ("C", "both"):
        for ctx in POINTS:
            yield Trial("C", ctx, None, 16)
    if experiment in ("D", "both"):
        for target in POINTS:
            # The final sampled token normally has not been decoded into KV.
            # Do not exceed the context. Always report the observed n_past.
            budget = min(target + 1, POINTS[-1]) - PROMPT_TOKENS
            yield Trial("D", POINTS[-1], target, budget)


def _one(pattern, text, name):
    matches = re.findall(pattern, text, re.MULTILINE)
    if len(matches) != 1:
        raise ValueError(f"{name}: expected one record, got {len(matches)}")
    return matches[0]


def parse_log(text, trial, layout):
    """b13304, one sequence, no shifting or session reuse. Never infer actual_len."""
    expected = {"n_head_kv": layout.kv_heads, "n_embd_head_k": layout.head_dim,
                "n_embd_head_v": layout.head_dim, "n_seq_max": 1, "n_ubatch": 1}
    for field, value in expected.items():
        logged = _one(rf"\b{field}[ \t]*=[ \t]*(\d+)[ \t\r]*$", text, field)
        if int(logged) != value:
            raise ValueError(f"{field}: expected {value}, got {logged}")
    cells, layers, k_type, v_type = _one(
        r"size\s*=\s*[\d.]+ MiB\s*\(\s*(\d+) cells,\s*(\d+) layers,\s*1/1 seqs\),"
        r"\s*K \((\w+)\):[\d. ]+MiB,\s*V \((\w+)\):", text, "KV allocation")
    effective = int(cells)
    if int(layers) != layout.layers or (k_type, v_type) != (layout.dtype, layout.dtype):
        raise ValueError("KV layers or dtype differ from configuration")
    ctx, batch, predict = map(int, _one(
        r"generate: n_ctx = (\d+), n_batch = (\d+), n_predict = (\d+)", text, "generate"))
    if (ctx, batch, predict) != (effective, 1, trial.predict):
        raise ValueError("context, batch or prediction budget mismatch")
    if trial.experiment == "D" and effective != trial.requested_ctx:
        raise ValueError("D requires a fixed effective context")
    prompt = int(_one(r"number of tokens in prompt = (\d+)", text, "prompt"))
    total = int(_one(r"common_perf_print:\s+samplers time\s*=\s*[\d.]+ ms\s*/\s*(\d+) tokens",
                     text, "sampler count"))
    past = [int(n) for n in re.findall(r"(?:^|[ \t])n_past = (\d+)[ \t\r]*$", text, re.M)]
    if not past or any(b < a for a, b in zip(past, past[1:])):
        raise ValueError("missing or decreasing n_past")
    actual = past[-1]
    generated = total - prompt
    if not (prompt == PROMPT_TOKENS and 0 < generated <= predict
            and prompt <= actual <= effective and total - actual in (0, 1)):
        raise ValueError("inconsistent prompt, sampler or KV length")
    if trial.experiment == "C" and (total > POINTS[0] or generated != predict):
        raise ValueError("C requires the same complete short workload")
    buffers = re.findall(r"\bCPU\s+KV buffer size\s*=\s*(\d+(?:\.\d+)?) MiB", text)
    if len(buffers) > 1 or len(buffers) != text.count("KV buffer size"):
        raise ValueError("ambiguous or non-CPU KV buffers")
    # The log rounds the CPU buffer to hundredths of a MiB.
    reserved = round(Decimal(buffers[0]) * schema.MIB) if buffers else None
    if reserved == 0:
        raise ValueError("empty KV buffer")
    return {EFFECTIVE: effective, LENGTH: actual, "prompt_tokens": prompt,
            "generated_tokens": generated, "reserved_buffer_bytes": reserved}


def kv_row(run_id, version, trial, layout, facts):
    reserved = trial.experiment == "C"
    tokens = facts[EFFECTIVE] if reserved else facts[LENGTH]
    observed = facts["reserved_buffer_bytes"] if reserved else None
    method = ("cpu_kv_buffer_rounded_mib" if observed is not None else
              "reservation_unavailable" if reserved else "usage_unavailable")
    row = {RUN: run_id, VERSION: version, REQUESTED: trial.requested_ctx,
           EFFECTIVE: facts[EFFECTIVE], LENGTH: facts[LENGTH], THEORY: layout.bytes_for(tokens),
           OBSERVED: observed, METHOD: method}
    schema.validate_row("kv", row)
    return row


def _resources(manifest_path):
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8-sig"))
    entry, = [f for f in manifest["files"] if f[benchmark.PRECISION] == PRECISION]
    model = Path(entry["path"])
    tag = manifest["llama_cpp_tag"]
    engine = Path("bin") / f"llama-{tag}" / "llama-completion.exe"
    hashes = validate.make_manifest([engine, model])
    if (not entry["bytes"] or model.stat().st_size != entry["bytes"]
            or hashes[str(model)] != entry["sha256"]):
        raise ValueError("Q8_0 size or SHA-256 mismatch")
    return tag, engine, model, hashes


def run_experiments(experiment, config_path, model_config, manifest_path, *, execute=False):
    config_bytes = Path(config_path).read_bytes()
    cfg = json.loads(config_bytes.decode("utf-8-sig"))
    model_bytes = Path(model_config).read_bytes()
    layout = layout_from_config(json.loads(model_bytes.decode("utf-8-sig")), cfg["kv_dtype"])
    if cfg["cpu_only"] is not True or cfg["ctx"] != POINTS[-1]:
        raise ValueError("CPU-only configuration with ctx=2048 required")
    trials = list(plan(experiment))
    if not execute:
        print(f"DRY RUN {PRECISION} {layout} {layout.bytes_per_token} B/token")
        for trial in trials:
            nominal = trial.target_len or trial.requested_ctx
            print(trial, f"nominal theory={layout.bytes_for(nominal) / schema.MIB:g} MiB")
        return None

    threads = _positive_int(cfg["threads"], "threads")
    if not cfg[VERSION].strip():
        raise ValueError("experiment_version required")
    tag, engine, model, hashes = _resources(manifest_path)
    hashes[str(model_config)] = hashlib.sha256(model_bytes).hexdigest()
    batch = "kv-" + uuid4().hex
    output = Path("results/processed") / batch
    output.mkdir(parents=True, exist_ok=False)
    (output / "model_config.json").write_bytes(model_bytes)
    (output / "experiment.json").write_bytes(config_bytes)
    prompt = benchmark.make_prompt(PROMPT_TOKENS)
    previous = {}
    path = output / "kv_cache.csv"
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=schema.KV_COLUMNS)
        writer.writeheader()
        for trial in trials:
            stage = trial.experiment
            run_id = f"{batch}-{stage}-{trial.target_len or trial.requested_ctx}"
            folder = Path("results/raw") / run_id
            case = dict(cfg, ctx=trial.requested_ctx, n_gen=trial.predict, n_input=PROMPT_TOKENS)
            command = benchmark.completion_command([str(engine)], model, case, threads, folder)
            command.extend(["--batch-size", "1", "--ubatch-size", "1", "--parallel", "1",
                            "--no-context-shift", "--verbose-prompt", "--verbosity", "5"])
            case_bytes = json.dumps(case, ensure_ascii=False, indent=2).encode("utf-8")
            result = benchmark.record_run(folder, command, prompt, case_bytes, hashes, {
                **asdict(trial), VERSION: cfg[VERSION], benchmark.PRECISION: PRECISION,
                "batch_id": batch, "threads": threads, "llama_cpp_tag": tag,
                "layout": asdict(layout),
            })
            if result.returncode or result.error or not result.peak_mem_bytes:
                raise ValueError(f"{run_id}: process or peak measurement failed")
            facts = parse_log((folder / "stderr.txt").read_text(encoding="utf-8"), trial, layout)
            answer = (folder / "stdout.txt").read_bytes().rstrip(b"\r\n")
            prior = previous.get(stage, b"")
            if not answer or not answer.startswith(prior) or (stage == "C" and prior and answer != prior):
                raise ValueError(f"{run_id}: generation path mismatch")
            previous[stage] = answer
            row = kv_row(run_id, cfg[VERSION], trial, layout, facts)
            benchmark._save(folder / "observation.json", {
                **asdict(trial), **facts, **row, benchmark.PEAK: result.peak_mem_bytes,
                "peak_method": result.method,
                "target_reached": facts[LENGTH] == trial.target_len if stage == "D" else None,
            })
            writer.writerow(row)
            stream.flush()
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=["C", "D", "both"], default="both")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--model-config", type=Path, default=MODEL_CONFIG)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--execute", action="store_true", help="Explicitly enable CPU inference")
    args = parser.parse_args(argv)
    try:
        path = run_experiments(args.experiment, args.config, args.model_config,
                               args.manifest, execute=args.execute)
    except (OSError, KeyError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    if path:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
