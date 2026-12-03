$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
& .\.venv\Scripts\python.exe -m sdm_ingest run --mode incremental
exit $LASTEXITCODE
