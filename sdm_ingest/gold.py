import numpy as np
import pandas as pd

from .aoi_grid import load_grid
from .dictionary import GOLD_COLUMNS
from .utils import get_logger, merge_species_rows, read_csv_typed, read_json, write_csv_atomic


def neighbor_table(cells, ring_fn):
    rows_c, rows_n = [], []
    for cell in cells:
        for nbr in ring_fn(cell, 1):
            rows_c.append(cell)
            rows_n.append(nbr)
    return pd.DataFrame({'h3_index': rows_c, 'nbr': rows_n})


def neighbor_means(panel, nbrs, min_neighbors):
    values = panel[['h3_index', 'year', 'ndvi_median', 'forest_loss_pct']].rename(columns={'h3_index': 'nbr'})
    joined = nbrs.merge(values, on='nbr', how='inner')
    grouped = joined.groupby(['h3_index', 'year']).agg(
        neighbor_ndvi_mean=('ndvi_median', 'mean'),
        n_ndvi=('ndvi_median', 'count'),
        neighbor_forest_loss_pct=('forest_loss_pct', 'mean'),
        n_loss=('forest_loss_pct', 'count'),
    ).reset_index()
    grouped.loc[grouped['n_ndvi'] < min_neighbors, 'neighbor_ndvi_mean'] = np.nan
    grouped.loc[grouped['n_loss'] < min_neighbors, 'neighbor_forest_loss_pct'] = np.nan
    return grouped[['h3_index', 'year', 'neighbor_ndvi_mean', 'neighbor_forest_loss_pct']]


def version_tag(paths):
    pinned = read_json(paths.pinned_assets)
    keys = ['sentinel2', 'cloud_score', 'hansen', 'worldpop', 'viirs_v21', 'viirs_v22', 'chirps', 'era5', 'srtm', 'wdpa']
    return ';'.join(f'{k}={pinned[k]}' for k in keys if k in pinned)


def build_gold(cfg, paths, species, wm, run_id, ring_fn=None):
    if ring_fn is None:
        import h3
        ring_fn = h3.grid_ring
    log = get_logger()
    grid_all = load_grid(paths)
    gee = read_csv_typed(paths.gee_silver)
    osm = read_csv_typed(paths.osm_silver)
    gbif = read_csv_typed(paths.gbif_silver)
    tag = version_tag(paths)
    years = cfg.years()
    min_neighbors = cfg.get('h3.min_neighbors', 3)
    out = []
    for spec in species:
        sid = spec['id']
        grid = grid_all[grid_all['species_id'] == sid]
        if grid.empty:
            continue
        panel = grid[['species_id', 'h3_index', 'zone_type', 'dist_to_core_km', 'elevation_mean', 'slope_mean']].merge(
            pd.DataFrame({'year': years}), how='cross')
        if not gee.empty:
            g = gee[gee['species_id'] == sid].drop(columns='species_id')
            panel = panel.merge(g, on=['h3_index', 'year'], how='left')
        if not osm.empty:
            o = osm[osm['species_id'] == sid][['h3_index', 'year', 'osm_snapshot_date', 'dist_to_road_km',
                                                 'dist_to_settlement_km', 'osm_qc', 'retrieved_at_utc']]
            o = o.rename(columns={'retrieved_at_utc': 'osm_retrieved'})
            panel = panel.merge(o, on=['h3_index', 'year'], how='left')
        if not gbif.empty:
            c = gbif[gbif['species_id'] == sid][['h3_index', 'year', 'gbif_presence_count']]
            panel = panel.merge(c, on=['h3_index', 'year'], how='left')
        for col in ['ndvi_median', 'ndwi_median', 'ndvi_valid_obs', 'forest_loss_pct', 'forest_loss_cum_3yr',
                    'forest_area_start_km2', 'pop_density', 'nightlight_mean', 'precip_total_mm', 'temp_mean_c',
                    'dist_to_road_km', 'dist_to_settlement_km', 'gbif_presence_count']:
            if col not in panel.columns:
                panel[col] = np.nan
        for col in ['ndvi_qc', 'forest_loss_qc', 'pop_qc', 'nightlight_qc', 'precip_qc', 'temp_qc', 'osm_qc',
                    'pop_nature', 'nightlight_version', 'osm_snapshot_date', 'retrieved_at_utc', 'osm_retrieved']:
            if col not in panel.columns:
                panel[col] = None
        nbrs = neighbor_table(grid['h3_index'].tolist(), ring_fn)
        panel = panel.merge(neighbor_means(panel, nbrs, min_neighbors), on=['h3_index', 'year'], how='left')
        last = wm.get('gbif', sid)
        covered = panel['year'] <= (last if last is not None else -1)
        panel['gbif_presence_count'] = panel['gbif_presence_count'].where(~covered, panel['gbif_presence_count'].fillna(0))
        panel['target_presence'] = pd.Series(pd.NA, index=panel.index, dtype='Int64')
        panel.loc[panel['gbif_presence_count'] > 0, 'target_presence'] = 1
        panel['gbif_presence_count'] = panel['gbif_presence_count'].astype('Int64')
        panel['ndvi_valid_obs'] = panel['ndvi_valid_obs'].round().astype('Int64')
        panel['scientific_name'] = spec['scientific_name']
        panel['is_partial_year'] = panel['year'].map(cfg.is_partial)
        stamps = panel[['retrieved_at_utc', 'osm_retrieved']]
        panel['retrieved_at_utc'] = stamps.max(axis=1)
        panel['source_version_tag'] = tag
        panel['ingest_run_id'] = run_id
        out.append(panel[GOLD_COLUMNS])
        log.info('%s: Gold %d baris', sid, len(panel))
    gold = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=GOLD_COLUMNS)
    gold = merge_species_rows(paths.gold_csv, gold, [sp['id'] for sp in species])
    gold = gold.sort_values(['species_id', 'year', 'h3_index']).reset_index(drop=True)
    write_csv_atomic(gold, paths.gold_csv)
    return gold
