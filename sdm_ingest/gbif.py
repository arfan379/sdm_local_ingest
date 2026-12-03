import json
import time
import zipfile

import h3
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .utils import get_logger, merge_species_rows, read_csv_typed, read_json, utcnow_iso, write_csv_atomic

RECORD_COLUMNS = [
    'gbifID', 'taxonKey', 'speciesKey', 'scientificName', 'decimalLatitude', 'decimalLongitude',
    'coordinateUncertaintyInMeters', 'year', 'month', 'eventDate', 'basisOfRecord',
    'occurrenceStatus', 'issues', 'datasetKey', 'publishingOrgKey', 'institutionCode',
    'countryCode', 'individualCount', 'lastInterpreted', 'license',
]
BRONZE_COLUMNS = ['species_id'] + RECORD_COLUMNS + ['retrieved_at_utc', 'ingest_run_id']


def make_session():
    session = requests.Session()
    policy = Retry(total=5, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504), allowed_methods=('GET',))
    session.mount('https://', HTTPAdapter(max_retries=policy))
    session.headers.update({'User-Agent': 'sdm-ingest/1.0'})
    return session


def resolve_taxa(cfg, session, spec):
    base = cfg.get('gbif.api_url')
    accepted = set(cfg.get('gbif.accept_match_types'))
    taxa = []
    for name in spec['gbif_names']:
        resp = session.get(f'{base}/species/match', params={'name': name, 'strict': 'true'}, timeout=60)
        resp.raise_for_status()
        body = resp.json()
        if body.get('matchType') not in accepted or 'usageKey' not in body:
            raise RuntimeError(f"nama tidak cocok di GBIF backbone: {name} ({body.get('matchType')})")
        taxa.append({'name': name, 'taxon_key': int(body['usageKey']), 'match_type': body['matchType'],
                     'status': body.get('status'), 'rank': body.get('rank'),
                     'canonical_name': body.get('canonicalName')})
    return taxa


def _params(keys, year, bbox, month=None):
    params = [('taxonKey', k) for k in keys]
    params += [('hasCoordinate', 'true'), ('year', str(year)),
               ('decimalLatitude', f'{bbox[0]:.5f},{bbox[1]:.5f}'),
               ('decimalLongitude', f'{bbox[2]:.5f},{bbox[3]:.5f}')]
    if month:
        params.append(('month', str(month)))
    return params


def count_records(cfg, session, keys, year, bbox, month=None):
    base = cfg.get('gbif.api_url')
    resp = session.get(f'{base}/occurrence/search', params=_params(keys, year, bbox, month) + [('limit', 0)], timeout=60)
    resp.raise_for_status()
    return int(resp.json()['count'])


def _normalize(item):
    row = {c: item.get(c) for c in RECORD_COLUMNS}
    row['gbifID'] = str(item.get('gbifID') or item.get('key'))
    issues = item.get('issues') or []
    row['issues'] = ';'.join(issues) if isinstance(issues, list) else issues
    return row


def _fetch(cfg, session, keys, year, bbox, month=None):
    base = cfg.get('gbif.api_url')
    page = cfg.get('gbif.page_size', 300)
    params = _params(keys, year, bbox, month)
    total = count_records(cfg, session, keys, year, bbox, month)
    if total == 0:
        return []
    if total > 100000 - page:
        if month is not None:
            raise RuntimeError('jumlah rekaman melebihi batas pagination GBIF pada tingkat bulan')
        rows = []
        for m in range(1, 13):
            rows.extend(_fetch(cfg, session, keys, year, bbox, m))
        return rows
    rows = []
    offset = 0
    while True:
        resp = session.get(f'{base}/occurrence/search', params=params + [('limit', page), ('offset', offset)], timeout=120)
        resp.raise_for_status()
        body = resp.json()
        results = body.get('results', [])
        rows.extend(_normalize(r) for r in results)
        if body.get('endOfRecords') or not results:
            break
        offset += page
        time.sleep(0.2)
    if len(rows) != total:
        raise RuntimeError(f'jumlah rekaman GBIF tidak sama dengan count API ({len(rows)} vs {total}) tahun {year}')
    return rows


def bronze_path(paths, species_id):
    return paths.bronze_gbif / f'occurrences_{species_id}.csv'


def plan_years(cfg, wm, species_id, mode, years, force):
    last = wm.get('gbif', species_id)
    if force or mode == 'backfill' or last is None:
        return years
    recent = set(years[-cfg.get('gbif.recent_years', 2):])
    return [y for y in years if y in recent or y > last]


def ingest_species(cfg, paths, wm, session, spec, grid, mode, run_id, force=False):
    log = get_logger()
    sid = spec['id']
    years = cfg.years()
    target = plan_years(cfg, wm, sid, mode, years, force)
    if not target:
        log.info('%s: tidak ada tahun GBIF yang perlu ditarik', sid)
        return
    taxa = resolve_taxa(cfg, session, spec)
    keys = [t['taxon_key'] for t in taxa]
    margin = cfg.get('gbif.bbox_margin_deg', 0.05)
    bbox = (grid['lat'].min() - margin, grid['lat'].max() + margin,
            grid['lng'].min() - margin, grid['lng'].max() + margin)
    existing = read_csv_typed(bronze_path(paths, sid))
    stamp = utcnow_iso()
    fresh = []
    for year in target:
        rows = _fetch(cfg, session, keys, year, bbox)
        log.info('%s: GBIF %d -> %d rekaman', sid, year, len(rows))
        df = pd.DataFrame(rows, columns=RECORD_COLUMNS)
        df['species_id'] = sid
        df['retrieved_at_utc'] = stamp
        df['ingest_run_id'] = run_id
        fresh.append(df[BRONZE_COLUMNS])
    new = pd.concat(fresh, ignore_index=True) if fresh else pd.DataFrame(columns=BRONZE_COLUMNS)
    if not existing.empty:
        existing = existing[~existing['year'].isin(target)]
        new = pd.concat([existing, new], ignore_index=True)
    new = new.drop_duplicates('gbifID', keep='last')
    write_csv_atomic(new[BRONZE_COLUMNS], bronze_path(paths, sid))
    wm.set('gbif', sid, max(years))
    update_reference(paths, sid, spec, taxa=taxa)


def update_reference(paths, sid, spec, taxa=None, stats=None):
    ref = read_csv_typed(paths.species_reference)
    columns = ['species_id', 'scientific_name', 'taxon_keys', 'taxon_names', 'n_records_raw',
               'n_records_pass', 'n_hex_years', 'n_years', 'feasibility_status', 'updated_utc']
    if ref.empty:
        ref = pd.DataFrame(columns=columns)
    for col in columns:
        if col not in ref.columns:
            ref[col] = None
        ref[col] = ref[col].astype('object')
    if not (ref['species_id'] == sid).any():
        ref = pd.concat([ref, pd.DataFrame([{'species_id': sid, 'scientific_name': spec['scientific_name']}])], ignore_index=True)
    mask = ref['species_id'] == sid
    if taxa:
        ref.loc[mask, 'taxon_keys'] = ','.join(str(t['taxon_key']) for t in taxa)
        ref.loc[mask, 'taxon_names'] = '|'.join(t['name'] for t in taxa)
    if stats:
        for k, v in stats.items():
            ref.loc[mask, k] = v
    ref.loc[mask, 'updated_utc'] = utcnow_iso()
    write_csv_atomic(ref[columns], paths.species_reference)


def classify(cfg, df, grid_cells):
    reason = pd.Series('', index=df.index)

    def mark(cond, label):
        nonlocal reason
        reason = reason.mask((reason == '') & cond, label)

    allowed = {v.upper() for v in cfg.get('gbif.basis_of_record')}
    rejected = {v.upper() for v in cfg.get('gbif.reject_issues')}
    status = df['occurrenceStatus'].astype('string').str.strip().str.upper()
    basis = df['basisOfRecord'].astype('string').str.strip().str.upper()
    present = {v.upper() for v in cfg.get('gbif.present_status_values', ['PRESENT', 'DETECTED'])}
    mark(status.notna() & ~status.isin(present), 'not_present')
    mark(~basis.isin(allowed), 'basis_of_record')
    mark(df['decimalLatitude'].isna() | df['decimalLongitude'].isna(), 'no_coordinates')
    has_bad = df['issues'].fillna('').astype(str).apply(lambda s: bool(rejected.intersection(s.upper().split(';'))))
    mark(has_bad, 'geospatial_issue')
    unc = pd.to_numeric(df['coordinateUncertaintyInMeters'], errors='coerce')
    if not cfg.get('gbif.allow_null_uncertainty', False):
        mark(unc.isna(), 'no_uncertainty')
    mark(unc > cfg.get('gbif.max_uncertainty_m', 1000), 'uncertainty_too_high')
    year = pd.to_numeric(df['year'], errors='coerce')
    mark(year.isna() | (year < cfg.start_date.year) | (year > cfg.last_panel_year()), 'year_out_of_window')
    res = cfg.get('h3.resolution')
    cells = pd.Series([
        h3.latlng_to_cell(la, lo, res) if reason.iloc[i] == '' else None
        for i, (la, lo) in enumerate(zip(df['decimalLatitude'], df['decimalLongitude']))
    ], index=df.index)
    mark(~cells.isin(grid_cells) | cells.isna(), 'outside_aoi')
    out = df.copy()
    out['h3_index'] = cells
    out['reject_reason'] = reason.replace('', 'pass')
    out['year'] = year
    return out


def build_silver(cfg, paths, species, grids, wm):
    log = get_logger()
    counts, audits = [], []
    for spec in species:
        sid = spec['id']
        raw = read_csv_typed(bronze_path(paths, sid))
        if raw.empty:
            log.warning('%s: bronze GBIF kosong', sid)
            update_reference(paths, sid, spec, stats={'n_records_raw': 0, 'n_records_pass': 0, 'n_hex_years': 0,
                                                       'n_years': 0, 'feasibility_status': 'descriptive_only'})
            continue
        cells = set(grids[grids['species_id'] == sid]['h3_index'])
        flagged = classify(cfg, raw, cells)
        audit = flagged['reject_reason'].value_counts().rename_axis('reject_reason').reset_index(name='n')
        audit.insert(0, 'species_id', sid)
        audits.append(audit)
        passed = flagged[flagged['reject_reason'] == 'pass']
        grouped = (passed.groupby(['h3_index', 'year']).size().reset_index(name='gbif_presence_count'))
        grouped['year'] = grouped['year'].astype(int)
        grouped.insert(0, 'species_id', sid)
        counts.append(grouped)
        n_hex_years = len(grouped)
        n_years = grouped['year'].nunique() if n_hex_years else 0
        min_ready = cfg.get('gbif.feasibility_min_hex_years', 50)
        min_exploratory = cfg.get('gbif.feasibility_exploratory_min_hex_years', 30)
        min_years = cfg.get('gbif.feasibility_min_years', 3)
        if n_hex_years >= min_ready and n_years >= min_years:
            status = 'model_ready'
        elif n_hex_years >= min_exploratory and n_years >= min_years:
            status = 'exploratory'
        else:
            status = 'descriptive_only'
        update_reference(paths, sid, spec, stats={'n_records_raw': len(raw), 'n_records_pass': len(passed),
                                                   'n_hex_years': n_hex_years, 'n_years': n_years,
                                                   'feasibility_status': status})
        log.info('%s: %d mentah, %d lolos, %d hex-tahun, %d tahun -> %s', sid, len(raw), len(passed), n_hex_years, n_years, status)
    columns = ['species_id', 'h3_index', 'year', 'gbif_presence_count']
    out = pd.concat(counts, ignore_index=True) if counts else pd.DataFrame(columns=columns)
    ids = [sp['id'] for sp in species]
    merged = merge_species_rows(paths.gbif_silver, out[columns], ids)
    if audits:
        merge_species_rows(paths.gbif_audit, pd.concat(audits, ignore_index=True), ids)
    return merged


def reconcile_counts(cfg, paths, session, species, grids):
    rows = []
    for spec in species:
        sid = spec['id']
        raw = read_csv_typed(bronze_path(paths, sid))
        if raw.empty:
            continue
        keys = [t['taxon_key'] for t in resolve_taxa(cfg, session, spec)]
        g = grids[grids['species_id'] == sid]
        margin = cfg.get('gbif.bbox_margin_deg', 0.05)
        bbox = (g['lat'].min() - margin, g['lat'].max() + margin, g['lng'].min() - margin, g['lng'].max() + margin)
        for year in sorted(raw['year'].dropna().astype(int).unique()):
            api = count_records(cfg, session, keys, year, bbox)
            local = int((raw['year'] == year).sum())
            rows.append({'species_id': sid, 'year': year, 'api_count': api, 'local_count': local, 'match': api == local})
    return pd.DataFrame(rows)


def request_download(cfg, paths, species):
    from pygbif import occurrences as occ
    session = make_session()
    keys = []
    for spec in species:
        keys.extend(t['taxon_key'] for t in resolve_taxa(cfg, session, spec))
    queries = ['country = ID', 'hasCoordinate = TRUE', f'year >= {cfg.start_date.year}']
    queries.append('taxonKey in [' + ','.join(str(k) for k in sorted(set(keys))) + ']')
    result = occ.download(queries, pred_type='and')
    key = result[0] if isinstance(result, tuple) else result
    row = pd.DataFrame([{'download_key': key, 'requested_utc': utcnow_iso(), 'status': 'PREPARING', 'doi': None,
                         'species': ','.join(s['id'] for s in species)}])
    old = read_csv_typed(paths.gbif_downloads)
    write_csv_atomic(pd.concat([old, row], ignore_index=True) if not old.empty else row, paths.gbif_downloads)
    return key


def fetch_download(cfg, paths, key):
    from pygbif import occurrences as occ
    meta = occ.download_meta(key)
    status = meta.get('status')
    doi = meta.get('doi')
    log = pd.read_csv(paths.gbif_downloads, dtype=str) if paths.gbif_downloads.exists() else pd.DataFrame()
    if not log.empty and (log['download_key'] == key).any():
        log.loc[log['download_key'] == key, ['status', 'doi']] = [status, doi]
        write_csv_atomic(log, paths.gbif_downloads)
    if status != 'SUCCEEDED':
        return status, doi, None
    paths.gbif_releases.mkdir(parents=True, exist_ok=True)
    occ.download_get(key, path=str(paths.gbif_releases))
    archive = paths.gbif_releases / f'{key}.zip'
    with zipfile.ZipFile(archive) as zf:
        member = [n for n in zf.namelist() if n.endswith('.csv')][0]
        target = paths.gbif_releases / f'{key}.csv'
        with zf.open(member) as src, open(target, 'wb') as dst:
            dst.write(src.read())
    return status, doi, target


def uncertainty_summary(paths, species):
    rows = []
    for spec in species:
        raw = read_csv_typed(bronze_path(paths, spec['id']))
        if raw.empty:
            continue
        unc = pd.to_numeric(raw['coordinateUncertaintyInMeters'], errors='coerce')
        buckets = pd.cut(unc, [-1, 100, 1000, 5000, 1e12], labels=['<=100m', '100-1000m', '1-5km', '>5km'])
        counts = buckets.value_counts().reindex(['<=100m', '100-1000m', '1-5km', '>5km'], fill_value=0)
        row = {'species_id': spec['id'], 'no_uncertainty': int(unc.isna().sum())}
        row.update({k: int(v) for k, v in counts.items()})
        rows.append(row)
    return pd.DataFrame(rows)


def screen_names(cfg, session, names, year_range, max_uncertainty):
    base = cfg.get('gbif.api_url')
    rows = []
    for name in names:
        match = session.get(f'{base}/species/match', params={'name': name, 'strict': 'true'}, timeout=60)
        match.raise_for_status()
        body = match.json()
        if body.get('matchType') != 'EXACT' or 'usageKey' not in body:
            rows.append({'name': name, 'taxon_key': None, 'with_coords': None, 'precise': None, 'precise_years': None})
            continue
        key = int(body['usageKey'])
        common = [('taxonKey', key), ('country', 'ID'), ('hasCoordinate', 'true'),
                  ('hasGeospatialIssue', 'false'), ('year', f'{year_range[0]},{year_range[1]}'), ('limit', 0)]
        total = session.get(f'{base}/occurrence/search', params=common, timeout=60)
        total.raise_for_status()
        precise = session.get(f'{base}/occurrence/search', params=common + [
            ('coordinateUncertaintyInMeters', f'0,{max_uncertainty}'), ('facet', 'year'), ('facetLimit', 100)], timeout=60)
        precise.raise_for_status()
        pj = precise.json()
        facets = pj.get('facets') or []
        years = len(facets[0].get('counts', [])) if facets else 0
        rows.append({'name': name, 'taxon_key': key, 'with_coords': int(total.json()['count']),
                     'precise': int(pj['count']), 'precise_years': years})
    return pd.DataFrame(rows)


def precise_points(cfg, session, name, year_range, max_uncertainty):
    base = cfg.get('gbif.api_url')
    match = session.get(f'{base}/species/match', params={'name': name, 'strict': 'true'}, timeout=60)
    match.raise_for_status()
    body = match.json()
    if body.get('matchType') != 'EXACT' or 'usageKey' not in body:
        raise RuntimeError(f'nama tidak cocok di GBIF backbone: {name}')
    params = [('taxonKey', int(body['usageKey'])), ('country', 'ID'), ('hasCoordinate', 'true'),
              ('hasGeospatialIssue', 'false'), ('year', f'{year_range[0]},{year_range[1]}'),
              ('coordinateUncertaintyInMeters', f'0,{max_uncertainty}')]
    rows = []
    offset = 0
    while True:
        resp = session.get(f'{base}/occurrence/search', params=params + [('limit', 300), ('offset', offset)], timeout=120)
        resp.raise_for_status()
        page = resp.json()
        results = page.get('results', [])
        for item in results:
            rows.append({'lat': item.get('decimalLatitude'), 'lng': item.get('decimalLongitude'), 'year': item.get('year')})
        if page.get('endOfRecords') or not results:
            break
        offset += 300
    df = pd.DataFrame(rows, columns=['lat', 'lng', 'year'])
    return df.dropna().reset_index(drop=True)


def cluster_bins(points, size=0.25):
    if points.empty:
        return pd.DataFrame(columns=['lat_min', 'lng_min', 'lat_max', 'lng_max', 'n_records', 'n_years'])
    df = points.copy()
    df['lat_min'] = (df['lat'] // size) * size
    df['lng_min'] = (df['lng'] // size) * size
    out = (df.groupby(['lat_min', 'lng_min']).agg(n_records=('year', 'size'), n_years=('year', 'nunique'))
           .reset_index().sort_values('n_records', ascending=False))
    out['lat_max'] = out['lat_min'] + size
    out['lng_max'] = out['lng_min'] + size
    return out[['lat_min', 'lng_min', 'lat_max', 'lng_max', 'n_records', 'n_years']]


def reject_sources(cfg, paths, session, spec, grid, reason='no_uncertainty', top=10):
    raw = read_csv_typed(bronze_path(paths, spec['id']))
    if raw.empty:
        return pd.DataFrame(columns=['datasetKey', 'title', 'n'])
    flagged = classify(cfg, raw, set(grid['h3_index']))
    counts = flagged[flagged['reject_reason'] == reason]['datasetKey'].value_counts().head(top)
    base = cfg.get('gbif.api_url')
    rows = []
    for key, n in counts.items():
        title = None
        try:
            resp = session.get(f'{base}/dataset/{key}', timeout=30)
            resp.raise_for_status()
            title = resp.json().get('title')
        except Exception:
            title = None
        rows.append({'datasetKey': key, 'title': title, 'n': int(n)})
    return pd.DataFrame(rows, columns=['datasetKey', 'title', 'n'])
