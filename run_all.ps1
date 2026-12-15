$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
Push-Location -LiteralPath $PSScriptRoot
try {
    & $python -B -X utf8 -m scripts.run_logged -- $python -B -X utf8 (Join-Path $PSScriptRoot 'run_all.py') @args
    $code = $LASTEXITCODE
}
finally {
    Pop-Location
}
exit $code
