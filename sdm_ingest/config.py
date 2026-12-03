import hashlib
import json
import os
from datetime import date, datetime
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent


def _expand(value):
    if isinstance(value, str):
        return os.path.expandvars(value)
    if isinstance(value, list):
        return [_expand(v) for v in value]
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    return value


def _as_date(value):
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


class Config:
    def __init__(self, raw, root=ROOT):
        self.raw = raw
        self.root = Path(root)
        window = raw['window']
        end = window['end_date']
        self.end_date = date.today() if str(end).lower() == 'today' else _as_date(end)
        self.start_date = _as_date(window['start_date'])

    def get(self, dotted, default=None):
        node = self.raw
        for part in dotted.split('.'):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    @property
    def assets(self):
        return self.raw['assets']

    @property
    def species(self):
        return self.raw['species']

    @property
    def gee_project(self):
        return self.get('project.gee_project')

    @property
    def staging(self):
        path = Path(self.get('project.staging_dir', 'staging'))
        return path if path.is_absolute() else self.root / path

    @property
    def drive_dir(self):
        value = self.get('project.drive_dir')
        if not value or str(value).startswith('$'):
            return None
        return Path(value)

    def require_env(self, need_drive=False):
        if not self.gee_project or str(self.gee_project).startswith('$'):
            raise RuntimeError('GEE_PROJECT belum diisi di file .env')
        if need_drive and self.drive_dir is None:
            raise RuntimeError('DRIVE_DIR belum diisi di file .env')

    def species_ids(self):
        return [s['id'] for s in self.species]

    def select_species(self, ids=None):
        if not ids:
            return list(self.species)
        known = {s['id']: s for s in self.species}
        missing = [i for i in ids if i not in known]
        if missing:
            raise KeyError(f'spesies tidak dikenal: {missing}')
        return [known[i] for i in ids]

    def last_panel_year(self):
        end = self.end_date
        complete = end >= date(end.year, 12, 31)
        if self.get('window.include_partial_year', True) or complete:
            return end.year
        return end.year - 1

    def years(self):
        return list(range(self.start_date.year, self.last_panel_year() + 1))

    def forest_years(self):
        return list(range(self.start_date.year - 2, self.last_panel_year() + 1))

    def year_bounds(self, year):
        return date(year, 1, 1), min(date(year, 12, 31), self.end_date)

    def is_partial(self, year):
        return self.year_bounds(year)[1] < date(year, 12, 31)

    def grid_config_hash(self, spec):
        payload = {
            'res': self.get('h3.resolution'),
            'buffer_km': self.get('h3.buffer_km'),
            'inner': self.get('h3.inner_buffer_km'),
            'land': self.get('h3.min_land_fraction'),
            'wdpa': self.assets['wdpa'],
            'hansen': self.assets['hansen'],
            'srtm': self.assets['srtm'],
            'names': spec.get('wdpa_name_contains', []),
            'bbox': spec.get('bbox'),
            'ids': spec.get('wdpa_ids') or [],
        }
        text = json.dumps(payload, sort_keys=True)
        return hashlib.sha1(text.encode()).hexdigest()[:10]

    def config_hash(self):
        text = json.dumps(self.raw, sort_keys=True, default=str)
        return hashlib.sha256(text.encode()).hexdigest()[:16]


def load_config(path=None):
    load_dotenv(ROOT / '.env')
    path = Path(path) if path else ROOT / 'config.yaml'
    with open(path, encoding='utf-8') as handle:
        raw = yaml.safe_load(handle)
    return Config(_expand(raw), root=path.parent)


class Paths:
    def __init__(self, cfg):
        s = cfg.staging
        self.staging = s
        self.bronze = s / 'bronze'
        self.bronze_gbif = self.bronze / 'gbif'
        self.bronze_osm = self.bronze / 'osm'
        self.bronze_gee = self.bronze / 'gee'
        self.gee_chunks = self.bronze_gee / 'chunks'
        self.gbif_releases = self.bronze_gbif / 'releases'
        self.silver = s / 'silver'
        self.aoi = self.silver / 'aoi'
        self.gold = s / 'gold'
        self.manifest = s / 'manifest'
        self.logs = s / 'logs'
        self.cache = s / 'cache'
        self.base_grid = self.silver / 'h3_base_grid.csv'
        self.gee_silver = self.silver / 'gee_features_annual.csv'
        self.osm_silver = self.silver / 'osm_proximity_annual.csv'
        self.gbif_silver = self.silver / 'gbif_hex_year.csv'
        self.gbif_audit = self.silver / 'gbif_filter_audit.csv'
        self.gold_csv = self.gold / 'gold_species_panel.csv'
        self.gold_xlsx = self.gold / 'gold_species_panel_summary.xlsx'
        self.watermark = self.manifest / 'watermark.csv'
        self.run_log = self.manifest / 'run_log.csv'
        self.availability_log = self.manifest / 'source_availability_log.csv'
        self.qc_report = self.manifest / 'qc_report.csv'
        self.pinned_assets = self.manifest / 'pinned_assets.json'
        self.grid_meta = self.manifest / 'grid_meta.json'
        self.species_reference = self.manifest / 'species_reference.csv'
        self.gbif_downloads = self.manifest / 'gbif_downloads.csv'
        self.reverify_report = self.manifest / 'reverify_report.csv'
        self.lock = s / '.run.lock'

    def ensure(self):
        for d in (self.bronze_gbif, self.bronze_osm, self.bronze_gee, self.gee_chunks,
                  self.gbif_releases, self.silver, self.aoi, self.gold, self.manifest,
                  self.logs, self.cache):
            d.mkdir(parents=True, exist_ok=True)
