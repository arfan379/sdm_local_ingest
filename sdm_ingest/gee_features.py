import shutil
from datetime import timedelta

import ee
import pandas as pd

from .aoi_grid import load_grid
from .coverage import Coverage
from .gee_client import call, reduce_with_split
from .utils import chunk_frame, get_logger, merge_species_rows, read_csv_typed, read_json, utcnow_iso, write_csv_atomic

GROUP_COLUMNS = {
    'optical': ['ndvi_median', 'ndwi_median', 'ndvi_valid_obs'],
    'forest': ['forest_loss_frac', 'forest_start_frac'],
    'pop': ['pop_sum'],
    'nightlight': ['nightlight_mean'],
    'climate': ['precip_total_mm', 'temp_mean_c'],
}
GROUP_ORDER = ['optical', 'forest', 'pop', 'nightlight', 'climate']
_COUNT_CACHE = {}


def group_years(cfg, group):
    return cfg.forest_years() if group == 'forest' else cfg.years()


def _end_exclusive(end):
    return (end + timedelta(days=1)).isoformat()


def collection_count(cfg, asset, start, end_exclusive):
    key = (asset, start, end_exclusive)
    if key not in _COUNT_CACHE:
        col = ee.ImageCollection(asset).filterDate(start, end_exclusive)
        _COUNT_CACHE[key] = call(cfg, lambda: col.size().getInfo())
    return _COUNT_CACHE[key]


def optical_image(cfg, region, year):
    start, end = cfg.year_bounds(year)
    s, e = start.isoformat(), _end_exclusive(end)
    threshold = cfg.get('gee.cloud_score_threshold', 0.6)
    s2 = ee.ImageCollection(cfg.assets['sentinel2']).filterBounds(region).filterDate(s, e)
    cs = ee.ImageCollection(cfg.assets['cloud_score']).filterBounds(region).filterDate(s, e)

    def indices(img):
        img = img.updateMask(img.select('cs_cdf').gte(threshold))
        ndvi = img.normalizedDifference(['B8', 'B4']).rename('ndvi')
        ndwi = img.normalizedDifference(['B3', 'B8']).rename('ndwi')
        return ndvi.addBands(ndwi)

    col = s2.linkCollection(cs, ['cs_cdf']).map(indices)
    return (col.select('ndvi').median().rename('ndvi_median')
            .addBands(col.select('ndwi').median().rename('ndwi_median'))
            .addBands(col.select('ndvi').count().rename('ndvi_valid_obs')))


def forest_image(cfg, year):
    hansen = ee.Image(cfg.assets['hansen'])
    forest = hansen.select('treecover2000').unmask(0).gte(cfg.get('gee.tree_cover_threshold', 30))
    lossyear = hansen.select('lossyear').unmask(0)
    code = year - 2000
    loss = forest.And(lossyear.eq(code)).rename('forest_loss_frac')
    start_forest = forest.And(lossyear.eq(0).Or(lossyear.gte(code))).rename('forest_start_frac')
    return loss.addBands(start_forest)


def pop_image(cfg, year):
    col = ee.ImageCollection(cfg.assets['worldpop']).filter(ee.Filter.eq('year', year))
    return col.mosaic().select('population').rename('pop_sum')


def nightlight_image(cfg, cov, year):
    key = cov.viirs_source(year)
    col = ee.ImageCollection(cfg.assets[key]).filterDate(f'{year}-01-01', f'{year + 1}-01-01')
    return col.select('average').mean().rename('nightlight_mean')


def climate_image(cfg, cov, year):
    start, end = cfg.year_bounds(year)
    s, e = start.isoformat(), _end_exclusive(end)
    parts = []
    if cov.covered('precip_total_mm', year):
        expected_days = (end - start).days + 1
        if collection_count(cfg, cfg.assets['chirps'], s, e) >= expected_days:
            col = ee.ImageCollection(cfg.assets['chirps']).filterDate(s, e)
            parts.append(col.select('precipitation').sum().rename('precip_total_mm'))
    if cov.covered('temp_mean_c', year):
        months = end.month if (end + timedelta(days=1)).day == 1 else end.month - 1
        if months > 0 and collection_count(cfg, cfg.assets['era5'], s, e) >= months:
            col = ee.ImageCollection(cfg.assets['era5']).filterDate(s, e)
            parts.append(col.select('temperature_2m').mean().subtract(273.15).rename('temp_mean_c'))
    return merge_bands(parts)


def merge_bands(parts):
    if not parts:
        return None
    image = parts[0]
    for extra in parts[1:]:
        image = image.addBands(extra)
    return image


def group_spec(cfg, cov, group, year):
    if group == 'optical':
        return {'kind': 'polygon', 'reducer': ee.Reducer.mean(), 'scale': cfg.get('gee.optical_scale_m', 20),
                'make': lambda rows: optical_image(cfg, region_of(rows), year)}
    if group == 'forest':
        return {'kind': 'polygon', 'reducer': ee.Reducer.mean(), 'scale': cfg.get('gee.forest_scale_m', 30),
                'make': lambda rows: forest_image(cfg, year)}
    if group == 'pop':
        return {'kind': 'polygon', 'reducer': ee.Reducer.sum(), 'scale': cfg.get('gee.pop_scale_m', 100),
                'make': lambda rows: pop_image(cfg, year)}
    if group == 'nightlight':
        return {'kind': 'polygon', 'reducer': ee.Reducer.mean(), 'scale': cfg.get('gee.nightlight_scale_m', 500),
                'make': lambda rows: nightlight_image(cfg, cov, year)}
    return {'kind': 'point', 'reducer': ee.Reducer.first(), 'scale': cfg.get('gee.climate_scale_m', 5566),
            'make': lambda rows: climate_image(cfg, cov, year)}


def region_of(rows):
    pad = 0.01
    return ee.Geometry.Rectangle([float(rows['lng'].min()) - pad, float(rows['lat'].min()) - pad,
                                  float(rows['lng'].max()) + pad, float(rows['lat'].max()) + pad])


def extract_rows(cfg, cov, group, year, rows):
    spec = group_spec(cfg, cov, group, year)
    columns = GROUP_COLUMNS[group]
    return reduce_with_split(cfg, spec['make'], rows, spec['kind'], spec['reducer'], spec['scale'], columns)


def version_label(cfg, cov, group, year):
    a = cfg.assets
    if group == 'optical':
        return f"{a['sentinel2']}+{a['cloud_score']}"
    if group == 'forest':
        return a['hansen']
    if group == 'pop':
        return a['worldpop']
    if group == 'nightlight':
        key = cov.viirs_source(year)
        return a[key] if key else ''
    return f"{a['chirps']}+{a['era5']}"


def consolidated_path(paths, group, species_id, year):
    return paths.bronze_gee / f'{group}_{species_id}_{year}.csv'


def plan_years(cfg, wm, source, sid, mode, years, force):
    last = wm.get(source, sid)
    if force or mode == 'backfill' or last is None:
        return years
    if mode == 'incremental':
        return [y for y in years if y > last or cfg.is_partial(y)]
    refresh = set(years[-cfg.get('window.refresh_years', 2):])
    return [y for y in years if y in refresh or y > last or cfg.is_partial(y)]


def run_group_year(cfg, paths, cov, grid, meta, sid, group, year, run_id, force):
    log = get_logger()
    if not cov.group_covered(group, year):
        log.info('%s/%s %d: di luar cakupan sumber, dilewati', sid, group, year)
        return False
    partial = cfg.is_partial(year)
    folder = paths.gee_chunks / group / sid / meta['grid_hash'] / str(year)
    marker = folder / '.partial'
    if folder.exists() and (force or partial or marker.exists()):
        shutil.rmtree(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if partial:
        marker.touch()
    chunk_size = cfg.get('gee.chunk_size', 1000)
    for number, chunk in chunk_frame(grid, chunk_size):
        target = folder / f'chunk_{number:05d}.csv'
        if target.exists() and target.stat().st_size > 0:
            continue
        frame = extract_rows(cfg, cov, group, year, chunk)
        write_csv_atomic(frame, target)
        log.info('%s/%s %d: chunk %d/%d', sid, group, year, number + 1, -(-len(grid) // chunk_size))
    parts = [pd.read_csv(f, dtype={'h3_index': str}) for f in sorted(folder.glob('chunk_*.csv'))]
    df = pd.concat(parts, ignore_index=True)
    for col in GROUP_COLUMNS[group]:
        if col not in df.columns:
            df[col] = float('nan')
    df.insert(0, 'species_id', sid)
    df.insert(2, 'year', year)
    df['is_partial_year'] = partial
    df['source_version'] = version_label(cfg, cov, group, year)
    df['retrieved_at_utc'] = utcnow_iso()
    df['ingest_run_id'] = run_id
    write_csv_atomic(df, consolidated_path(paths, group, sid, year))
    return True


def ingest(cfg, paths, wm, cov, species, mode, run_id, force=False, groups=None):
    meta_all = read_json(paths.grid_meta)
    for spec in species:
        sid = spec['id']
        grid = load_grid(paths, sid)
        meta = meta_all[sid]
        for group in (groups or GROUP_ORDER):
            years = plan_years(cfg, wm, f'gee_{group}', sid, mode, group_years(cfg, group), force)
            for year in years:
                done = run_group_year(cfg, paths, cov, grid, meta, sid, group, year, run_id, force)
                if done and not cfg.is_partial(year):
                    wm.set(f'gee_{group}', sid, year)


def build_silver(cfg, paths, species, cov):
    log = get_logger()
    min_obs = cfg.get('gee.min_valid_obs', 3)
    projected = cfg.get('worldpop.projected_from_year', 2025)
    out = []
    for spec in species:
        sid = spec['id']
        grid = load_grid(paths, sid)[['h3_index', 'hex_area_km2']]
        years = cfg.forest_years()
        base = grid[['h3_index']].merge(pd.DataFrame({'year': years}), how='cross')
        base.insert(0, 'species_id', sid)
        stamps = pd.Series('', index=base.index)
        for group in GROUP_ORDER:
            frames = []
            for year in group_years(cfg, group):
                df = read_csv_typed(consolidated_path(paths, group, sid, year))
                if not df.empty:
                    frames.append(df)
            if not frames:
                for col in GROUP_COLUMNS[group]:
                    base[col] = float('nan')
                continue
            data = pd.concat(frames, ignore_index=True)
            keep = ['h3_index', 'year'] + GROUP_COLUMNS[group] + ['retrieved_at_utc']
            data = data[keep].rename(columns={'retrieved_at_utc': f'_ts_{group}'})
            base = base.merge(data, on=['h3_index', 'year'], how='left')
        ts_cols = [c for c in base.columns if c.startswith('_ts_')]
        base['retrieved_at_utc'] = base[ts_cols].max(axis=1) if ts_cols else ''
        base = base.drop(columns=ts_cols)
        base = base.merge(grid, on='h3_index', how='left')
        partial = base['year'].map(cfg.is_partial)
        base['forest_loss_km2'] = base['forest_loss_frac'] * base['hex_area_km2']
        base['forest_area_start_km2'] = base['forest_start_frac'] * base['hex_area_km2']
        valid = base['forest_start_frac'] > 0
        pct = (base['forest_loss_frac'] / base['forest_start_frac'] * 100.0).where(valid)
        base['forest_loss_pct'] = pct.where(~((pct > 100.0) & (pct <= 100.01)), 100.0)
        pop_covered = base['year'].map(lambda y: cov.covered('pop_density', y))
        base['pop_density'] = (base['pop_sum'] / base['hex_area_km2']).where(base['pop_sum'].notna())
        no_settlement = pop_covered & base['pop_sum'].isna()
        base.loc[no_settlement, 'pop_density'] = 0.0
        base['ndvi_valid_obs'] = base['ndvi_valid_obs'].round()
        cum = cumulative_loss(base)
        base = base.merge(cum, on=['h3_index', 'year'], how='left')
        base['ndvi_qc'] = qc_column(base, 'ndvi_median', cov, 'ndvi_median', partial)
        low = (base['ndvi_qc'].isin(['ok', 'partial_year'])) & (base['ndvi_valid_obs'] < min_obs)
        base.loc[low, 'ndvi_qc'] = 'low_obs'
        gap_rate = base.groupby('year')['ndvi_median'].transform(lambda v: v.isna().mean())
        gap = (gap_rate >= cfg.get('quality.max_null_rate', 0.5)) & base['ndvi_median'].isna() & (base['ndvi_qc'] == 'no_data')
        base.loc[gap, 'ndvi_qc'] = 'regional_gap'
        base['forest_loss_qc'] = qc_column(base, 'forest_loss_pct', cov, 'forest_loss_pct', partial)
        base.loc[(base['forest_loss_qc'] == 'no_data') & (base['forest_start_frac'] == 0), 'forest_loss_qc'] = 'no_forest_base'
        base['pop_qc'] = qc_column(base, 'pop_density', cov, 'pop_density', partial)
        base.loc[no_settlement & (base['pop_qc'] != 'out_of_coverage'), 'pop_qc'] = 'no_settlement'
        base['nightlight_qc'] = qc_column(base, 'nightlight_mean', cov, 'nightlight_mean', partial)
        base['precip_qc'] = qc_column(base, 'precip_total_mm', cov, 'precip_total_mm', partial, missing_label='partial_coverage')
        base['temp_qc'] = qc_column(base, 'temp_mean_c', cov, 'temp_mean_c', partial, missing_label='partial_coverage')
        base['nightlight_version'] = base['year'].map(lambda y: cfg.assets.get(cov.viirs_source(y) or '', ''))
        base['pop_nature'] = ['projected' if y >= projected else 'estimated' for y in base['year']]
        out.append(base)
        get_logger().info('%s: silver GEE %d baris', sid, len(base))
    cols = ['species_id', 'h3_index', 'year', 'ndvi_median', 'ndwi_median', 'ndvi_valid_obs', 'ndvi_qc',
            'forest_loss_km2', 'forest_area_start_km2', 'forest_loss_pct', 'forest_loss_cum_3yr', 'forest_loss_qc',
            'pop_density', 'pop_nature', 'pop_qc', 'nightlight_mean', 'nightlight_version', 'nightlight_qc',
            'precip_total_mm', 'precip_qc', 'temp_mean_c', 'temp_qc', 'retrieved_at_utc']
    df = pd.concat(out, ignore_index=True)[cols] if out else pd.DataFrame(columns=cols)
    return merge_species_rows(paths.gee_silver, df, [sp['id'] for sp in species])


def qc_column(df, value_col, cov, feature, partial, missing_label='no_data'):
    covered = df['year'].map(lambda y: cov.covered(feature, y))
    qc = pd.Series('ok', index=df.index)
    qc[df[value_col].isna()] = missing_label
    qc[~covered] = 'out_of_coverage'
    qc = qc.mask((qc == 'ok') & partial, 'partial_year')
    return qc


def cumulative_loss(base):
    cols = ['h3_index', 'year', 'forest_loss_km2', 'forest_area_start_km2']
    t0 = base[cols].rename(columns={'forest_loss_km2': 'l0'})[['h3_index', 'year', 'l0']]
    t1 = base[cols].assign(year=lambda d: d['year'] + 1).rename(columns={'forest_loss_km2': 'l1'})[['h3_index', 'year', 'l1']]
    t2 = base[cols].assign(year=lambda d: d['year'] + 2).rename(
        columns={'forest_loss_km2': 'l2', 'forest_area_start_km2': 'a2'})[['h3_index', 'year', 'l2', 'a2']]
    m = t0.merge(t1, on=['h3_index', 'year'], how='left').merge(t2, on=['h3_index', 'year'], how='left')
    total = m[['l0', 'l1', 'l2']].sum(axis=1, min_count=3)
    cum = (total / m['a2'] * 100.0).where(m['a2'] > 0)
    m['forest_loss_cum_3yr'] = cum.where(~((cum > 100.0) & (cum <= 100.01)), 100.0)
    return m[['h3_index', 'year', 'forest_loss_cum_3yr']]


def reverify(cfg, paths, cov, species, seed=42):
    log = get_logger()
    n_hex = cfg.get('quality.reverify_hex_per_species', 20)
    n_years = cfg.get('quality.reverify_years_per_species', 3)
    tol = cfg.get('quality.reverify_tolerance', 1e-6)
    results = []
    for spec in species:
        sid = spec['id']
        grid = load_grid(paths, sid)
        if grid.empty:
            continue
        sample = grid.sample(n=min(n_hex, len(grid)), random_state=seed)
        for group in GROUP_ORDER:
            years = [y for y in group_years(cfg, group) if consolidated_path(paths, group, sid, y).exists()]
            years = [y for y in years if not cfg.is_partial(y)]
            if not years:
                continue
            picked = pd.Series(years).sample(n=min(n_years, len(years)), random_state=seed).tolist()
            for year in picked:
                fresh = extract_rows(cfg, cov, group, year, sample)
                stored = read_csv_typed(consolidated_path(paths, group, sid, year))
                merged = fresh.merge(stored, on='h3_index', suffixes=('_new', '_old'))
                for col in GROUP_COLUMNS[group]:
                    new, old = merged[f'{col}_new'], merged[f'{col}_old']
                    both = new.notna() & old.notna()
                    diff = (new[both] - old[both]).abs()
                    scale = old[both].abs().clip(lower=1.0)
                    bad = int((diff / scale > tol).sum())
                    mismatch_null = int((new.isna() != old.isna()).sum())
                    results.append({'species_id': sid, 'group': group, 'year': year, 'column': col,
                                    'n_compared': int(len(merged)), 'n_value_mismatch': bad,
                                    'n_null_mismatch': mismatch_null, 'status': 'pass' if bad + mismatch_null == 0 else 'fail'})
        log.info('%s: verifikasi ulang GEE selesai', sid)
    return pd.DataFrame(results)


def diagnose(cfg, paths, cov, sid, year):
    grid = load_grid(paths, sid)
    sample = grid.sample(n=min(6, len(grid)), random_state=1)
    near = grid.iloc[(((grid['lat'] + 8.49) ** 2 + (grid['lng'] - 119.88) ** 2).argsort()[:3]).to_numpy()]
    rows = pd.concat([sample, near]).drop_duplicates('h3_index')
    out = {}
    for group in GROUP_ORDER:
        if not cov.group_covered(group, year):
            continue
        out[group] = extract_rows(cfg, cov, group, year, rows)
    return rows[['h3_index', 'lat', 'lng']], out, source_info(cfg, cov, year)


def source_info(cfg, cov, year):
    a = cfg.assets
    point = ee.Geometry.Point([119.883, -8.4915])
    info = {}
    col = ee.ImageCollection(a['worldpop']).filter(ee.Filter.eq('year', year))
    countries = call(cfg, lambda: col.aggregate_array('country').getInfo())
    info['worldpop_images'] = len(countries)
    info['worldpop_countries_ID_TL'] = [c for c in countries if c.startswith('ID') or c.startswith('TL')]
    for label, subset in (('all', col), ('IDN', col.filter(ee.Filter.eq('country', 'IDN')))):
        image = subset.mosaic().select('population')
        info[f'worldpop_value_{label}'] = call(cfg, lambda: image.reduceRegion(ee.Reducer.first(), point, 100).getInfo())
    vkey = cov.viirs_source(year)
    info['viirs_source'] = vkey
    if vkey:
        vc = ee.ImageCollection(a[vkey]).filterDate(f'{year}-01-01', f'{year + 1}-01-01')
        info['viirs_images'] = call(cfg, lambda: vc.size().getInfo())
        if info['viirs_images']:
            info['viirs_bands'] = call(cfg, lambda: vc.first().bandNames().getInfo())
            vimage = vc.select('average').mean()
            info['viirs_value_average'] = call(cfg, lambda: vimage.reduceRegion(ee.Reducer.first(), point, 500).getInfo())
    return info