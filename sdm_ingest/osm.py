import datetime as dt
import io
import os

import geopandas as gpd
import numpy as np
import osmnx as ox
import pandas as pd
import requests
import shapely
from shapely.geometry import box
from shapely.ops import unary_union

from .aoi_grid import core_polygon, load_grid, polygons_of
from .utils import get_logger, merge_species_rows, read_csv_typed, retry, utcnow_iso, write_csv_atomic

BRONZE_COLUMNS = ['species_id', 'h3_index', 'year', 'osm_snapshot_date', 'dist_to_road_km',
                  'dist_to_settlement_km', 'n_road_features', 'n_settlement_features', 'osm_qc',
                  'retrieved_at_utc', 'ingest_run_id']


def bronze_path(paths, species_id, year):
    return paths.bronze_osm / f'osm_proximity_{species_id}_{year}.csv'


def configure(cfg, paths, snapshot_date):
    ox.settings.use_cache = True
    ox.settings.cache_folder = str(paths.cache / 'osmnx')
    ox.settings.log_console = False
    ox.settings.requests_timeout = cfg.get('osm.request_timeout_s', 300)
    url = cfg.get('osm.overpass_url')
    if hasattr(ox.settings, 'overpass_url'):
        ox.settings.overpass_url = url
    else:
        ox.settings.overpass_endpoint = url
    suffix = f'[date:"{snapshot_date}T00:00:00Z"]' if snapshot_date else ''
    ox.settings.overpass_settings = '[out:json][timeout:{timeout}]{maxsize}' + suffix


def aoi_polygon(cfg, paths, species_id):
    core = core_polygon(paths, species_id)
    series = gpd.GeoSeries([core], crs=4326)
    utm = series.estimate_utm_crs()
    radius = (cfg.get('h3.buffer_km') + cfg.get('osm.margin_km')) * 1000.0
    buffered = series.to_crs(utm).iloc[0].buffer(radius)
    return gpd.GeoSeries([buffered], crs=utm).to_crs(4326).iloc[0], utm


def tile_boxes(poly, step):
    minx, miny, maxx, maxy = poly.bounds
    boxes = []
    for x in np.arange(minx, maxx, step):
        for y in np.arange(miny, maxy, step):
            tile = box(x, y, min(x + step, maxx), min(y + step, maxy))
            if tile.intersects(poly):
                boxes.append(tile.bounds)
    return boxes


def _query_bbox(bounds, tags):
    minx, miny, maxx, maxy = bounds
    if int(ox.__version__.split('.')[0]) >= 2:
        return ox.features_from_bbox((minx, miny, maxx, maxy), tags)
    return ox.features_from_bbox(maxy, miny, maxx, minx, tags)


class BadRequest(Exception):
    pass


def road_filter(cfg):
    values = ', '.join(cfg.get('osm.road_highway_values'))
    return f'highway in ({values}) and type:way'


def settlement_filter(cfg):
    places = ', '.join(cfg.get('osm.settlement_place_values'))
    uses = ', '.join(cfg.get('osm.settlement_landuse_values'))
    return f'place in ({places}) or (landuse in ({uses}) and geometry:polygon)'


def overpass_tags(cfg, kind):
    if kind == 'roads':
        return {'highway': cfg.get('osm.road_highway_values')}
    return {'place': cfg.get('osm.settlement_place_values'), 'landuse': cfg.get('osm.settlement_landuse_values')}


@retry(attempts=4, base_delay=30, exceptions=(Exception,))
def _fetch_overpass_tile(bounds, tags):
    try:
        return _query_bbox(bounds, tags)
    except Exception as exc:
        if type(exc).__name__ == 'InsufficientResponseError':
            return gpd.GeoDataFrame(geometry=[], crs=4326)
        raise


def _has_key(tags, key):
    if tags is None:
        return False
    if isinstance(tags, dict):
        return key in tags
    return any(item[0] == key for item in tags)


@retry(attempts=4, base_delay=30, exceptions=(Exception,), no_retry=(BadRequest,))
def _fetch_ohsome_tile(cfg, bounds, filter_text, date_text):
    key = os.environ.get('OHSOME_API_KEY')
    if not key:
        raise BadRequest('OHSOME_API_KEY belum diisi di file .env')
    minx, miny, maxx, maxy = bounds
    resp = requests.post(
        cfg.get('osm.ohsome_url'),
        json={'filter': filter_text, 'aoi': [minx, miny, maxx, maxy], 'time': f'{date_text}T00:00:00Z'},
        headers={'Authorization': key},
        timeout=cfg.get('osm.request_timeout_s', 300),
    )
    if resp.status_code in (400, 401, 403, 422):
        hint = ' (kuota ohsome habis: cek dashboard HeiGIT, tunggu pemulihan, atau atur osm.snapshot_step)' if 'quota' in resp.text.lower() else ''
        raise BadRequest(f'HTTP {resp.status_code}: {resp.text[:300]}{hint}')
    resp.raise_for_status()
    df = pd.read_parquet(io.BytesIO(resp.content))
    if df.empty:
        return gpd.GeoDataFrame({'is_road': []}, geometry=[], crs=4326)
    raw = df['geom'].tolist()
    geoms = shapely.from_wkb(raw) if isinstance(raw[0], (bytes, bytearray)) else raw
    flags = [_has_key(t, 'highway') for t in df['tags']]
    return gpd.GeoDataFrame({'is_road': flags}, geometry=list(geoms), crs=4326)


def fetch_ohsome_all(cfg, poly, date_text, label=''):
    log = get_logger()
    boxes = tile_boxes(poly, cfg.get('osm.tile_deg', 0.25))
    combined = f'({road_filter(cfg)}) or ({settlement_filter(cfg)})'
    frames = []
    for i, bounds in enumerate(boxes, start=1):
        gdf = _fetch_ohsome_tile(cfg, bounds, combined, date_text)
        log.info('OSM %s tile %d/%d: %d fitur', label, i, len(boxes), len(gdf))
        if len(gdf):
            frames.append(gdf)
    empty = gpd.GeoDataFrame(geometry=[], crs=4326)
    if not frames:
        return empty, empty
    merged = pd.concat(frames, ignore_index=True)
    merged = merged[merged.geometry.notna() & ~merged.geometry.is_empty]
    merged = merged.loc[~merged.geometry.to_wkb().duplicated()]
    merged = gpd.GeoDataFrame(merged, geometry='geometry', crs=4326)
    roads = merged[merged['is_road']][['geometry']]
    settle = merged[~merged['is_road']][['geometry']]
    return roads, settle


def fetch_features(cfg, poly, kind, label=''):
    log = get_logger()
    boxes = tile_boxes(poly, cfg.get('osm.tile_deg', 0.25))
    frames = []
    for i, bounds in enumerate(boxes, start=1):
        gdf = _fetch_overpass_tile(bounds, overpass_tags(cfg, kind))
        log.info('OSM %s tile %d/%d: %d fitur', label, i, len(boxes), len(gdf))
        if len(gdf):
            frames.append(gdf[['geometry']].reset_index(drop=True))
    if not frames:
        return gpd.GeoDataFrame(geometry=[], crs=4326)
    merged = pd.concat(frames, ignore_index=True)
    merged = merged[merged.geometry.notna() & ~merged.geometry.is_empty]
    merged = merged.loc[~merged.geometry.to_wkb().duplicated()]
    return gpd.GeoDataFrame(merged, geometry='geometry', crs=4326)


def nearest_km(points, features):
    if features.empty:
        return np.full(len(points), np.nan)
    frame = gpd.GeoDataFrame({'i': np.arange(len(points))}, geometry=points.values, crs=points.crs)
    joined = gpd.sjoin_nearest(frame, features[['geometry']], how='left', distance_col='d')
    best = joined.groupby('i')['d'].min()
    out = np.full(len(points), np.nan)
    out[best.index.to_numpy()] = best.to_numpy() / 1000.0
    return out


def snapshot_year(cfg, paths, spec, grid, year, run_id):
    sid = spec['id']
    backend = cfg.get('osm.backend', 'ohsome')
    historical = backend == 'ohsome' or cfg.get('osm.historical', True)
    date_text = f'{year}-01-01' if historical else dt.date.today().isoformat()
    if backend != 'ohsome':
        configure(cfg, paths, date_text if historical else None)
    poly, utm = aoi_polygon(cfg, paths, sid)
    if backend == 'ohsome':
        roads, settle = fetch_ohsome_all(cfg, poly, date_text, f'{sid} {year}')
    else:
        roads = fetch_features(cfg, poly, 'roads', f'{sid} {year} jalan')
        settle = fetch_features(cfg, poly, 'settlements', f'{sid} {year} permukiman')
    points = gpd.GeoSeries(gpd.points_from_xy(grid['lng'], grid['lat']), crs=4326).to_crs(utm)
    roads_utm = roads.to_crs(utm) if not roads.empty else roads
    settle_utm = settle.to_crs(utm) if not settle.empty else settle
    df = pd.DataFrame({
        'species_id': sid, 'h3_index': grid['h3_index'].to_numpy(), 'year': year,
        'osm_snapshot_date': date_text,
        'dist_to_road_km': nearest_km(points, roads_utm),
        'dist_to_settlement_km': nearest_km(points, settle_utm),
        'n_road_features': len(roads), 'n_settlement_features': len(settle),
    })
    good = 'ok' if historical else 'static_snapshot'
    df['osm_qc'] = np.where(df[['dist_to_road_km', 'dist_to_settlement_km']].isna().any(axis=1), 'no_features', good)
    df['retrieved_at_utc'] = utcnow_iso()
    df['ingest_run_id'] = run_id
    return df[BRONZE_COLUMNS]


def ingest(cfg, paths, wm, species, mode, run_id, force=False):
    log = get_logger()
    years = cfg.years()
    for spec in species:
        sid = spec['id']
        grid = load_grid(paths, sid)
        step = int(spec.get('osm_snapshot_step', cfg.get('osm.snapshot_step', 1)))
        snaps = [y for y in years if (y - years[0]) % step == 0]
        for index, snap in enumerate(snaps):
            end = snaps[index + 1] if index + 1 < len(snaps) else years[-1] + 1
            group = [y for y in years if snap <= y < end]
            if not force and all(bronze_path(paths, sid, y).exists() for y in group):
                continue
            df = snapshot_year(cfg, paths, spec, grid, snap, run_id)
            for year in group:
                out = df.copy()
                out['year'] = year
                if year != snap:
                    out['osm_qc'] = out['osm_qc'].replace({'ok': 'carried_snapshot'})
                write_csv_atomic(out, bronze_path(paths, sid, year))
                wm.set('osm', sid, year)
            log.info('%s: OSM snapshot %d untuk tahun %s selesai (%d jalan, %d permukiman)', sid, snap, group,
                     int(df['n_road_features'].iloc[0]), int(df['n_settlement_features'].iloc[0]))


def build_silver(cfg, paths, species):
    frames = []
    for spec in species:
        for year in cfg.years():
            df = read_csv_typed(bronze_path(paths, spec['id'], year))
            if not df.empty:
                frames.append(df)
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=BRONZE_COLUMNS)
    return merge_species_rows(paths.osm_silver, out, [sp['id'] for sp in species])
