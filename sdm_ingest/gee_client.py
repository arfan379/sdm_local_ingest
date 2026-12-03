import ee
import h3
import pandas as pd

from .utils import retry

SIZE_MARKERS = ('timed out', 'memory limit', 'too large', 'too many pixels')


class ChunkTooLarge(Exception):
    pass


def init_ee(cfg, interactive=False):
    if interactive:
        ee.Authenticate()
    ee.Initialize(project=cfg.gee_project)


def call(cfg, fn):
    def guarded():
        try:
            return fn()
        except ee.EEException as exc:
            text = str(exc).lower()
            if any(marker in text for marker in SIZE_MARKERS):
                raise ChunkTooLarge(str(exc)) from exc
            raise

    runner = retry(
        attempts=cfg.get('gee.retry_attempts', 4),
        base_delay=cfg.get('gee.retry_base_delay_s', 5),
        exceptions=(ee.EEException, ConnectionError, TimeoutError, OSError),
        no_retry=(ChunkTooLarge,),
    )(guarded)
    return runner()


def features_to_frame(info, columns):
    rows = [f.get('properties', {}) for f in info.get('features', [])]
    df = pd.DataFrame(rows)
    for col in columns:
        if col not in df.columns:
            df[col] = float('nan')
    return df[list(columns)]


def hex_polygon(h3_index):
    ring = [[lng, lat] for lat, lng in h3.cell_to_boundary(h3_index)]
    return ee.Geometry.Polygon([ring], geodesic=False)


def build_collection(rows, kind):
    features = []
    for idx, lat, lng in zip(rows['h3_index'], rows['lat'], rows['lng']):
        geom = ee.Geometry.Point([float(lng), float(lat)]) if kind == 'point' else hex_polygon(idx)
        features.append(ee.Feature(geom, {'h3_index': idx}))
    return ee.FeatureCollection(features)


def reduce_frame(cfg, image, rows, kind, reducer, scale, columns):
    collection = build_collection(rows, kind)
    image = image.addBands(ee.Image.constant(0).rename('padband'))
    reduced = image.reduceRegions(
        collection=collection,
        reducer=reducer,
        scale=scale,
        tileScale=cfg.get('gee.tile_scale', 4),
    )
    selected = reduced.select(['h3_index'] + list(columns), None, False)
    info = call(cfg, lambda: selected.getInfo())
    return features_to_frame(info, ['h3_index'] + list(columns))


def reduce_with_split(cfg, make_image, rows, kind, reducer, scale, columns):
    try:
        image = make_image(rows)
        if image is None:
            return pd.DataFrame(columns=['h3_index'] + list(columns))
        return reduce_frame(cfg, image, rows, kind, reducer, scale, columns)
    except ChunkTooLarge:
        if len(rows) <= cfg.get('gee.min_chunk_size', 100):
            raise
        mid = len(rows) // 2
        left = reduce_with_split(cfg, make_image, rows.iloc[:mid], kind, reducer, scale, columns)
        right = reduce_with_split(cfg, make_image, rows.iloc[mid:], kind, reducer, scale, columns)
        return pd.concat([left, right], ignore_index=True)
