from .utils import read_csv_typed

OPTICAL = ('ndvi_median', 'ndwi_median', 'ndvi_valid_obs')
FOREST = ('forest_loss_pct', 'forest_loss_cum_3yr', 'forest_area_start_km2', 'forest_loss_km2')


def load_availability(paths):
    df = read_csv_typed(paths.availability_log)
    if df.empty:
        return {}
    df = df[(df['status'] == 'ok') & df['species_id'].isna()]
    df = df.sort_values('probed_at_utc').drop_duplicates('source', keep='last')
    out = {}
    for row in df.itertuples(index=False):
        out[row.source] = {
            'asset_id': row.asset_id,
            'min_year': int(row.min_year),
            'max_year': int(row.max_year),
        }
    return out


class Coverage:
    def __init__(self, cfg, avail):
        self.cfg = cfg
        self.avail = avail

    def _within(self, key, year, floor=None):
        entry = self.avail.get(key)
        if not entry:
            return False
        low = entry['min_year'] if floor is None else max(floor, entry['min_year'])
        return low <= year <= entry['max_year']

    def viirs_source(self, year):
        for key in ('viirs_v22', 'viirs_v21'):
            if self._within(key, year):
                return key
        return None

    def covered(self, feature, year):
        if feature in OPTICAL:
            return self._within('sentinel2', year) and self._within('cloud_score', year)
        if feature in FOREST:
            return self._within('hansen', year, floor=2001)
        if feature == 'pop_density':
            return self._within('worldpop', year)
        if feature == 'nightlight_mean':
            return self.viirs_source(year) is not None
        if feature == 'precip_total_mm':
            return self._within('chirps', year)
        if feature == 'temp_mean_c':
            return self._within('era5', year)
        raise KeyError(feature)

    def group_covered(self, group, year):
        members = {
            'optical': ['ndvi_median'],
            'forest': ['forest_loss_pct'],
            'pop': ['pop_density'],
            'nightlight': ['nightlight_mean'],
            'climate': ['precip_total_mm', 'temp_mean_c'],
        }[group]
        return any(self.covered(f, year) for f in members)
