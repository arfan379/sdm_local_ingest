import hashlib
import json
import logging
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path

import pandas as pd

TYPED_COLUMNS = {'h3_index': str, 'gbifID': str, 'species_id': str, 'nightlight_version': str, 'osm_snapshot_date': str, 'pop_nature': str}


def utcnow_iso():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def new_run_id():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:6]


def get_logger():
    return logging.getLogger('sdm')


def setup_logging(log_dir, run_id):
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger('sdm')
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter('%(asctime)s %(levelname)s %(message)s')
    handlers = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(Path(log_dir) / f'run_{run_id}.log', encoding='utf-8'),
    ]
    for handler in handlers:
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger


def retry(attempts, base_delay, exceptions, no_retry=()):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            for attempt in range(attempts):
                try:
                    return fn(*args, **kwargs)
                except no_retry:
                    raise
                except exceptions as exc:
                    if attempt == attempts - 1:
                        raise
                    delay = base_delay * (2 ** attempt)
                    get_logger().warning(
                        'percobaan %d/%d gagal (%s: %s), ulang dalam %.0f detik',
                        attempt + 1, attempts, type(exc).__name__, exc, delay,
                    )
                    time.sleep(delay)

        return wrapper

    return decorator


def sha256_file(path, block=1 << 20):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        while True:
            data = handle.read(block)
            if not data:
                break
            digest.update(data)
    return digest.hexdigest()


def count_csv_rows(path):
    with open(path, 'rb') as handle:
        total = sum(1 for _ in handle)
    return max(total - 1, 0)


def write_csv_atomic(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    df.to_csv(tmp, index=False, encoding='utf-8')
    os.replace(tmp, path)


def read_csv_typed(path, **kwargs):
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    header = pd.read_csv(path, nrows=0).columns
    dtype = {k: v for k, v in TYPED_COLUMNS.items() if k in header}
    return pd.read_csv(path, dtype=dtype, **kwargs)


def write_json_atomic(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w', encoding='utf-8') as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, default=str)
    os.replace(tmp, path)


def read_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return {} if default is None else default
    with open(path, encoding='utf-8') as handle:
        return json.load(handle)


def chunk_frame(df, size):
    for start in range(0, len(df), size):
        yield start // size, df.iloc[start:start + size]


def merge_species_rows(path, new_df, species_ids):
    existing = read_csv_typed(path)
    if existing.empty or 'species_id' not in existing.columns:
        merged = new_df
    else:
        kept = existing[~existing['species_id'].isin(species_ids)]
        merged = pd.concat([kept, new_df], ignore_index=True) if len(kept) else new_df
        for col in new_df.columns:
            if col not in merged.columns:
                merged[col] = None
        merged = merged[[c for c in new_df.columns if c in merged.columns]]
    write_csv_atomic(merged, path)
    return merged