import hashlib

import ee
import geopandas as gpd
import h3
import numpy as np
import pandas as pd
from shapely import wkt
from shapely.geometry import MultiPolygon, Polygon, box, shape

from .gee_client import call, reduce_with_split
from .utils import chunk_frame, get_logger, read_csv_typed, read_json, utcnow_iso, write_csv_atomic, write_json_atomic

GRID_COLUMNS = ['species_id', 'h3_index', 'lat', 'lng', 'zone_type', 'dist_to_core_km',
                'elevation_mean', 'slope_mean', 'land_frac', 'hex_area_km2']


def polygons_of(geom):
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return list(geom.geoms)
    return [p for g in getattr(geom, 'geoms', []) for p in polygons_of(g)]


def wdpa_collection(cfg, spec):
    a = cfg.get('aoi')
    fc = ee.FeatureCollection(cfg.assets['wdpa']).filter(ee.Filter.stringContains(a['iso_field'], a['iso_value']))
    ids = spec.get('wdpa_ids') or []
    if ids:
        return fc.filter(ee.Filter.inList(a['id_field'], ids))
    conditions = [ee.Filter.stringContains(a['name_field'], n) for n in spec['wdpa_name_contains']]
    combined = conditions[0]
    for item in conditions[1:]:
        combined = ee.Filter.Or(combined, item)
    return fc.filter(combined)


def list_candidates(cfg, query):
    a = cfg.get('aoi')
    fc = (ee.FeatureCollection(cfg.assets['wdpa'])
          .filter(ee.Filter.stringContains(a['iso_field'], a['iso_value']))
          .filter(ee.Filter.stringContains(a['name_field'], query))
          .limit(100))
    info = call(cfg, lambda: fc.select(['.*'], None, False).getInfo())
    return pd.DataFrame([f.get('properties', {}) for f in info.get('features', [])])


def fetch_core(cfg, spec):
    if spec.get('bbox'):
        west, south, east, north = spec['bbox']
        return box(west, south, east, north), pd.DataFrame([{'source': 'bbox', 'bbox': str(spec['bbox'])}])
    fc = wdpa_collection(cfg, spec)
    total = call(cfg, lambda: fc.size().getInfo())
    if total == 0:
        raise RuntimeError(f"tidak ada poligon WDPA untuk {spec['id']}; jalankan aoi-search lalu isi wdpa_ids")
    meta_info = call(cfg, lambda: fc.select(['.*'], None, False).getInfo())
    meta = pd.DataFrame([f.get('properties', {}) for f in meta_info.get('features', [])])
    geom = fc.geometry().simplify(cfg.get('aoi.simplify_m', 100))
    gj = call(cfg, lambda: geom.getInfo())
    return shape(gj), meta


def build_cells(cfg, core):
    series = gpd.GeoSeries([core], crs=4326)
    utm = series.estimate_utm_crs()
    core_utm = series.to_crs(utm).iloc[0]
    buffered = core_utm.buffer(cfg.get('h3.buffer_km') * 1000.0)
    buffered_wgs = gpd.GeoSeries([buffered], crs=utm).to_crs(4326).iloc[0]
    res = cfg.get('h3.resolution')
    cells = set()
    for poly in polygons_of(buffered_wgs):
        cells.update(h3.geo_to_cells(poly, res))
    return sorted(cells), core_utm, utm


def hex_metrics(cfg, cells, core_utm, utm):
    centers = [h3.cell_to_latlng(c) for c in cells]
    lat = np.array([c[0] for c in centers])
    lng = np.array([c[1] for c in centers])
    points = gpd.GeoSeries(gpd.points_from_xy(lng, lat), crs=4326).to_crs(utm)
    dist_km = points.distance(core_utm).to_numpy() / 1000.0
    inside = points.within(core_utm).to_numpy()
    inner = cfg.get('h3.inner_buffer_km')
    outer = cfg.get('h3.buffer_km')
    zone = np.where(inside, 'core', np.where(dist_km <= inner, f'inner_buffer_{inner}km', f'outer_buffer_{outer}km'))
    area = np.array([h3.cell_area(c, unit='km^2') for c in cells])
    return pd.DataFrame({
        'h3_index': cells, 'lat': lat, 'lng': lng, 'zone_type': zone,
        'dist_to_core_km': np.where(inside, 0.0, dist_km), 'hex_area_km2': area,
    })


def topography(cfg, df):
    a = cfg.assets
    srtm = ee.Image(a['srtm']).select('elevation')
    slope = ee.Terrain.slope(srtm)
    land = ee.Image(a['hansen']).select('datamask').eq(1)
    image = (srtm.rename('elevation_mean')
             .addBands(slope.rename('slope_mean'))
             .addBands(land.rename('land_frac')))
    columns = ['elevation_mean', 'slope_mean', 'land_frac']
    parts = []
    for _, chunk in chunk_frame(df, cfg.get('gee.chunk_size', 1000)):
        parts.append(reduce_with_split(cfg, lambda rows: image, chunk, 'polygon', ee.Reducer.mean(), 30, columns))
    return pd.concat(parts, ignore_index=True)


def grid_hash(cells):
    return hashlib.sha1('\n'.join(sorted(cells)).encode()).hexdigest()[:10]


def build_species_grid(cfg, paths, spec):
    log = get_logger()
    core, meta = fetch_core(cfg, spec)
    log.info('%s: %d poligon WDPA terpilih', spec['id'], len(meta))
    (paths.aoi / f"{spec['id']}.wkt").write_text(core.wkt, encoding='utf-8')
    meta.to_csv(paths.aoi / f"{spec['id']}_wdpa_selection.csv", index=False)
    cells, core_utm, utm = build_cells(cfg, core)
    log.info('%s: %d heksagon H3 sebelum filter daratan', spec['id'], len(cells))
    metrics = hex_metrics(cfg, cells, core_utm, utm)
    topo = topography(cfg, metrics)
    df = metrics.merge(topo, on='h3_index', how='left')
    df = df[df['land_frac'] >= cfg.get('h3.min_land_fraction', 0.5)].copy()
    df['species_id'] = spec['id']
    df['parent'] = [h3.cell_to_parent(c, 5) for c in df['h3_index']]
    df = df.sort_values(['parent', 'h3_index']).drop(columns='parent')
    df = df[GRID_COLUMNS].reset_index(drop=True)
    log.info('%s: %d heksagon daratan', spec['id'], len(df))
    return df


def ensure_grids(cfg, paths, species, force=False):
    log = get_logger()
    meta = read_json(paths.grid_meta)
    base = read_csv_typed(paths.base_grid)
    changed = False
    for spec in species:
        sid = spec['id']
        current = cfg.grid_config_hash(spec)
        present = not base.empty and (base['species_id'] == sid).any()
        if not force and present and meta.get(sid, {}).get('config_hash') == current:
            log.info('%s: grid sudah ada dan konfigurasi tidak berubah', sid)
            continue
        df = build_species_grid(cfg, paths, spec)
        if not base.empty:
            base = base[base['species_id'] != sid]
        base = pd.concat([base, df], ignore_index=True) if not base.empty else df
        meta[sid] = {'config_hash': current, 'grid_hash': grid_hash(df['h3_index'].tolist()),
                     'n_hex': int(len(df)), 'built_utc': utcnow_iso()}
        changed = True
        write_csv_atomic(base, paths.base_grid)
        write_json_atomic(meta, paths.grid_meta)
    if changed:
        base = base.sort_values(['species_id']).reset_index(drop=True)
        write_csv_atomic(base, paths.base_grid)
    return load_grid(paths)


def load_grid(paths, species_id=None):
    df = read_csv_typed(paths.base_grid)
    if species_id is not None and not df.empty:
        df = df[df['species_id'] == species_id].reset_index(drop=True)
    return df


def core_polygon(paths, species_id):
    return wkt.loads((paths.aoi / f'{species_id}.wkt').read_text(encoding='utf-8'))


def count_by_protected_area(cfg, points):
    a = cfg.get('aoi')
    wdpa = ee.FeatureCollection(cfg.assets['wdpa'])
    rows = []

    def tag(feature):
        hit = wdpa.filterBounds(feature.geometry())
        return (feature.set('pa_names', hit.aggregate_array(a['name_field']))
                .set('pa_ids', hit.aggregate_array(a['id_field'])))

    for _, chunk in chunk_frame(points, 400):
        feats = [ee.Feature(ee.Geometry.Point([float(r.lng), float(r.lat)]), {'year': int(r.year)})
                 for r in chunk.itertuples()]
        info = call(cfg, lambda: ee.FeatureCollection(feats).map(tag).getInfo())
        for f in info.get('features', []):
            props = f.get('properties', {})
            names = props.get('pa_names') or []
            ids = props.get('pa_ids') or []
            if not names:
                rows.append({'wdpa_id': None, 'name': '(di luar kawasan lindung)', 'year': props.get('year')})
            for i, nm in enumerate(names):
                rows.append({'wdpa_id': ids[i] if i < len(ids) else None, 'name': nm, 'year': props.get('year')})
    df = pd.DataFrame(rows, columns=['wdpa_id', 'name', 'year'])
    if df.empty:
        return df
    out = (df.groupby(['wdpa_id', 'name'], dropna=False)
           .agg(n_records=('year', 'size'), n_years=('year', 'nunique')).reset_index()
           .sort_values('n_records', ascending=False))
    return out
