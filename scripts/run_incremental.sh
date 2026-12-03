set -e
cd "$(dirname "$0")/.."
. .venv/bin/activate
python -m sdm_ingest run --mode incremental
