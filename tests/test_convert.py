"""Exercise only temporary Python stand-ins, never llama.cpp or a model."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import convert, schema


@pytest.fixture
def tools(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "fake tools"
    folder.mkdir()
    hf = folder / "hf"
    hf.mkdir()
    python = folder / "python.exe"
    python.touch()
    converter = folder / "convert_hf_to_gguf.py"
    converter.write_text(
        "import sys\nfrom pathlib import Path\n"
        "assert Path(sys.argv[1]).is_dir()\n"
        "assert sys.argv[2:5] == ['--outtype', 'f32', '--outfile']\n"
        "Path(sys.argv[5]).write_bytes(b'baseline')\n", encoding="utf-8")
    quantize = folder / "llama-quantize.exe"
    quantize.write_text(
        "import sys\nfrom pathlib import Path\n"
        "assert Path(sys.argv[1]).read_bytes() == b'baseline'\n"
        "Path(sys.argv[2]).write_bytes(sys.argv[3].encode('ascii'))\n", encoding="utf-8")

    calls = []
    logged = convert.run_logged.main

    def run_fake(argv):
        # Only substitute the executable at the boundary. Keep real failure logging.
        start = argv.index("--") + 1
        command = argv[start:]
        calls.append(command)
        assert command[0] in (str(python), str(quantize))
        script = command[1:] if command[0] == str(python) else command
        return logged([*argv[:start], sys.executable, "-B", *script])

    monkeypatch.setattr(convert.run_logged, "main", run_fake)
    args = ["--hf-dir", str(hf), "--converter", str(converter),
            "--quantize", str(quantize), "--convert-python", str(python),
            "--llama-cpp-tag", "test-tag"]
    return args, calls


def test_dry_run(tools, capsys):
    args, calls = tools
    assert convert.main([*args, "--dry-run"]) == 0
    files = [str(Path("models/gguf") / f"qwen2.5-0.5b-{p}.gguf") for p in schema.PRECISIONS]
    commands = [
        [args[7], args[3], args[1], "--outtype", "f32", "--outfile", files[0]],
        [args[5], files[0], files[1], "Q8_0"],
        [args[5], files[0], files[2], "Q4_K_M"],
    ]
    assert capsys.readouterr().out.splitlines() == [subprocess.list2cmdline(c) for c in commands]
    assert not calls
    assert not Path("models").exists() and not Path("results").exists()


def test_manifest_and_inputs(tools):
    args, calls = tools
    assert convert.main(args) == 0
    assert len(calls) == 3
    assert calls[0][0] == args[7]
    assert calls[1][1] == calls[2][1] == calls[0][-1]
    manifest = Path("results/processed/convert_manifest.json")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert data["llama_cpp_tag"] == "test-tag"
    contents = [b"baseline", b"Q8_0", b"Q4_K_M"]
    for record, precision, command, content in zip(
            data["files"], schema.PRECISIONS, calls, contents, strict=True):
        path = Path("models/gguf") / f"qwen2.5-0.5b-{precision}.gguf"
        assert path.read_bytes() == content
        assert record == {
            "precision": precision, "path": str(path), "bytes": len(content),
            "sha256": hashlib.sha256(content).hexdigest(), "command": command,
        }


@pytest.mark.parametrize("existing", [
    *(f"out/qwen2.5-0.5b-{p}.gguf" for p in schema.PRECISIONS), "meta.json",
])
def test_refuse_existing_before_any_command(tools, existing):
    args, calls = tools
    path = Path(existing)
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(b"keep")
    assert convert.main([*args, "--output-dir", "out", "--manifest", "meta.json"]) == 1
    assert path.read_bytes() == b"keep"
    assert not calls


def test_reject_measurement_python(tools):
    args, calls = tools
    args[7] = sys.executable
    assert convert.main(args) == 1
    assert not calls


def test_failed_quantization_stops_plan(tools):
    args, calls = tools
    Path(args[5]).write_text("raise SystemExit(3)\n", encoding="utf-8")
    assert convert.main(args) == 3
    assert len(calls) == 2
    assert Path("results/failures/001/exit_code.txt").read_text().strip() == "3"
    assert not Path("results/processed/convert_manifest.json").exists()
