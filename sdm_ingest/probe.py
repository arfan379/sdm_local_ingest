import re
from datetime import datetime, timezone

import ee
import pandas as pd
import requests

from .coverage import load_availability
from .gbif import resolve_taxa
from .gee_client import call
from .state import pin_assets
from .utils import get_logger, read_csv_typed, utcnow_iso, write_csv_atomic

COLLECTION_KEYS = ['sentinel2', 'cloud_score', 'worldpop', 'viirs_v21', 'viirs_v22', 'chirps', 'era5']


class ProbeError(RuntimeError):
    pass


def _year_from_ms(value):
    return datetime.fromtimestamp(float(value) / 1000.0, tz=timezone.utc).year


BIG_COLLECTIONS = ('sentinel2', 'cloud_score')
STATIC_SOURCES = ('srtm',)


def _fail(key, asset_id, exc):
    return {'source': key, 'asset_id': asset_id, 'min_year': None, 'max_year': None,
            'status': 'missing', 'detail': f'{type(exc).__name__}: {exc}'[:300]}


def probe_collection(cfg, key, asset_id):
    get_logger().info('probe %s: %s', key, asset_id)
    try:
        col = ee.ImageCollection(asset_id)
        if key in BIG_COLLECTIONS:
            point = ee.Geometry.Point([cfg.get('probe.lng', 105.3), cfg.get('probe.lat', -6.75)])
            col = col.filterBounds(point)
        low = call(cfg, lambda: col.aggregate_min('system:time_start').getInfo())
        high = call(cfg, lambda: col.aggregate_max('system:time_start').getInfo())
        if low is None or high is None:
            raise ProbeError('koleksi kosong')
        return {'source': key, 'asset_id': asset_id, 'min_year': _year_from_ms(low),
                'max_year': _year_from_ms(high), 'status': 'ok', 'detail': ''}
    except Exception as exc:
        return _fail(key, asset_id, exc)


def probe_static_image(cfg, key, asset_id):
    get_logger().info('probe %s: %s', key, asset_id)
    try:
        call(cfg, lambda: ee.data.getAsset(asset_id))
        return {'source': key, 'asset_id': asset_id, 'min_year': 2000, 'max_year': 9999,
                'status': 'ok', 'detail': 'aset statis'}
    except Exception as exc:
        return _fail(key, asset_id, exc)


def probe_hansen(cfg, key, asset_id):
    get_logger().info('probe %s: %s', key, asset_id)
    try:
        call(cfg, lambda: ee.data.getAsset(asset_id))
        match = re.search(r'_(\d{4})_v\d', asset_id)
        if not match:
            raise ProbeError('tahun tidak terbaca dari ID aset Hansen')
        return {'source': key, 'asset_id': asset_id, 'min_year': 2000, 'max_year': int(match.group(1)),
                'status': 'ok', 'detail': 'tahun akhir dari ID aset'}
    except Exception as exc:
        return _fail(key, asset_id, exc)


def probe_table(cfg, key, asset_id):
    get_logger().info('probe %s: %s', key, asset_id)
    try:
        size = call(cfg, lambda: ee.FeatureCollection(asset_id).limit(1).size().getInfo())
        status = 'ok' if size > 0 else 'missing'
        return {'source': key, 'asset_id': asset_id, 'min_year': 0, 'max_year': 9999,
                'status': status, 'detail': ''}
    except Exception as exc:
        return {'source': key, 'asset_id': asset_id, 'min_year': None, 'max_year': None,
                'status': 'missing', 'detail': str(exc)[:300]}


def probe_gbif(cfg, session, spec):
    rows = []
    taxa = resolve_taxa(cfg, session, spec)
    base = cfg.get('gbif.api_url')
    for taxon in taxa:
        r = session.get(f'{base}/occurrence/search', params={
            'taxonKey': taxon['taxon_key'], 'hasCoordinate': 'true', 'country': 'ID', 'limit': 0,
        }, timeout=60)
        r.raise_for_status()
        rows.append({'source': 'gbif', 'species_id': spec['id'], 'asset_id': taxon['taxon_key'],
                     'count': r.json().get('count'), 'status': 'ok', 'detail': taxon['name']})
    return rows


def run_probe(cfg, paths, run_id, session, species, accept_version_change=False):
    log = get_logger()
    rows = []
    for key in COLLECTION_KEYS:
        rows.append(probe_collection(cfg, key, cfg.assets[key]))
    rows.append(probe_hansen(cfg, 'hansen', cfg.assets['hansen']))
    rows.append(probe_static_image(cfg, 'srtm', cfg.assets['srtm']))
    rows.append(probe_table(cfg, 'wdpa', cfg.assets['wdpa']))
    for spec in species:
        get_logger().info('probe gbif: %s', spec['id'])
        rows.extend(probe_gbif(cfg, session, spec))
    stamp = utcnow_iso()
    for row in rows:
        row['probed_at_utc'] = stamp
        row['run_id'] = run_id
    new = pd.DataFrame(rows)
    old = read_csv_typed(paths.availability_log)
    merged = pd.concat([old, new], ignore_index=True) if not old.empty else new
    columns = ['probed_at_utc', 'run_id', 'source', 'species_id', 'asset_id', 'min_year',
               'max_year', 'count', 'status', 'detail']
    for col in columns:
        if col not in merged.columns:
            merged[col] = None
    write_csv_atomic(merged[columns], paths.availability_log)
    gee_rows = new[new['species_id'].isna()] if 'species_id' in new.columns else new
    missing = gee_rows[gee_rows['status'] != 'ok']
    for row in gee_rows.itertuples(index=False):
        log.info('probe %-12s %-55s %s-%s %s %s', row.source, row.asset_id, row.min_year, row.max_year, row.status, row.detail)
    viirs_ok = gee_rows[gee_rows['source'].isin(['viirs_v21', 'viirs_v22']) & (gee_rows['status'] == 'ok')]
    required_missing = missing[~missing['source'].isin(['viirs_v21', 'viirs_v22'])]
    if not required_missing.empty or viirs_ok.empty:
        names = ', '.join(missing['source'].tolist())
        raise ProbeError(f'sumber tidak tersedia: {names}')
    pin_assets(paths, cfg.assets, accept_change=accept_version_change)
    return load_availability(paths)
