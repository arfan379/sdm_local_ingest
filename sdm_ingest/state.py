import csv
from pathlib import Path

import pandas as pd

from .utils import read_json, utcnow_iso, write_csv_atomic, write_json_atomic


class Watermark:
    def __init__(self, path):
        self.path = Path(path)
        self.data = {}
        if self.path.exists() and self.path.stat().st_size > 0:
            df = pd.read_csv(self.path, dtype={'source': str, 'species_id': str})
            for row in df.itertuples(index=False):
                self.data[(row.source, row.species_id)] = (int(row.last_year), row.updated_utc)

    def get(self, source, species_id):
        entry = self.data.get((source, species_id))
        return entry[0] if entry else None

    def _flush(self):
        rows = [
            {'source': s, 'species_id': sp, 'last_year': y, 'updated_utc': ts}
            for (s, sp), (y, ts) in sorted(self.data.items())
        ]
        write_csv_atomic(pd.DataFrame(rows, columns=['source', 'species_id', 'last_year', 'updated_utc']), self.path)

    def set(self, source, species_id, year):
        current = self.get(source, species_id)
        if current is not None and current >= year:
            return
        self.data[(source, species_id)] = (int(year), utcnow_iso())
        self._flush()

    def reset(self, source, species_id):
        if (source, species_id) in self.data:
            del self.data[(source, species_id)]
            self._flush()


class RunLog:
    columns = ['run_id', 'stage', 'status', 'started_utc', 'finished_utc', 'seconds', 'detail']

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, **row):
        is_new = not self.path.exists() or self.path.stat().st_size == 0
        with open(self.path, 'a', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=self.columns)
            if is_new:
                writer.writeheader()
            writer.writerow({c: row.get(c, '') for c in self.columns})


class VersionChangeError(RuntimeError):
    pass


def pin_assets(paths, assets, accept_change=False):
    current = {k: v for k, v in assets.items()}
    pinned = read_json(paths.pinned_assets)
    changed = {k: (pinned[k], current[k]) for k in current if k in pinned and pinned[k] != current[k]}
    if changed and not accept_change:
        detail = '; '.join(f'{k}: {a} -> {b}' for k, (a, b) in changed.items())
        raise VersionChangeError(f'versi dataset berubah tanpa konfirmasi ({detail}). Gunakan --accept-version-change')
    write_json_atomic(current, paths.pinned_assets)
    return changed
