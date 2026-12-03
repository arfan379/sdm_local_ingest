import pandas as pd

from .aoi_grid import load_grid
from .dictionary import FEATURE_COLUMNS, GOLD_COLUMNS, QC_BY_FEATURE
from .utils import get_logger, write_csv_atomic

KEYS = ['species_id', 'h3_index', 'year']
REQUIRED_PROVENANCE = ['source_version_tag', 'retrieved_at_utc', 'ingest_run_id']
FORBIDDEN_COLUMNS = ['label_type', 'scenario_id', 'is_synthetic', 'pseudo_absence']


def _row(check, name, severity, status, detail=''):
    return {'check_id': check, 'name': name, 'severity': severity, 'status': status, 'detail': detail}


def q1_structure(gold):
    missing = [c for c in GOLD_COLUMNS if c not in gold.columns]
    dup = int(gold.duplicated(KEYS).sum())
    ok = not missing and dup == 0
    detail = f'kolom hilang={missing}; duplikat kunci={dup}'
    return _row('Q1', 'Struktur dan kunci unik', 'critical', 'pass' if ok else 'fail', detail)


def q2_ranges(cfg, gold):
    bad = []
    for col, (low, high) in cfg.get('quality.ranges').items():
        if col not in gold.columns:
            continue
        values = pd.to_numeric(gold[col], errors='coerce')
        mask = (values < low) | (values > high)
        n = int(mask.sum())
        if n:
            sub = gold.loc[mask]
            where = ','.join(f'{k}:{v}' for k, v in sub['species_id'].value_counts().items())
            bad.append(f'{col}: {n} nilai di luar [{low}, {high}], min {values[mask].min():.3f}, maks {values[mask].max():.3f}, spesies {where}')
    return _row('Q2', 'Rentang nilai', 'critical', 'fail' if bad else 'pass', '; '.join(bad))


def q3_completeness(cfg, gold):
    limit = cfg.get('quality.max_null_rate', 0.5)
    worst = {}
    for feature in FEATURE_COLUMNS:
        qc = QC_BY_FEATURE.get(feature)
        data = gold
        if qc and qc in gold.columns:
            data = gold[~gold[qc].isin(['out_of_coverage', 'partial_coverage', 'no_forest_base', 'no_settlement', 'regional_gap'])]
        if data.empty:
            continue
        rates = data.groupby(['species_id', 'year'])[feature].apply(lambda s: s.isna().mean())
        bad = rates[rates > limit]
        if len(bad):
            sid, year = bad.idxmax()
            worst[feature] = (float(bad.max()), int(len(bad)), sid, year)
    detail = '; '.join(f'{f}: maks {r:.2f} pada {n} spesies-tahun (terburuk {sid} {year})' for f, (r, n, sid, year) in worst.items())
    return _row('Q3', 'Kelengkapan di dalam cakupan sumber', 'critical', 'fail' if worst else 'pass', detail)


def q5_spatial(paths, gold):
    grid = load_grid(paths)
    cells = grid.groupby('species_id')['h3_index'].apply(set).to_dict()
    outside = 0
    for sid, part in gold.groupby('species_id'):
        outside += int((~part['h3_index'].isin(cells.get(sid, set()))).sum())
    zones = set(gold['zone_type'].dropna().unique())
    valid = all(z == 'core' or z.startswith('inner_buffer') or z.startswith('outer_buffer') for z in zones)
    ok = outside == 0 and valid
    return _row('Q5', 'Konsistensi spasial', 'critical', 'pass' if ok else 'fail',
                f'hex di luar grid={outside}; zona valid={valid}')


def q6_temporal(cfg, gold):
    years = set(gold['year'].unique())
    expected = set(cfg.years())
    outside = sorted(years - expected)
    flag_ok = bool((gold['is_partial_year'] == gold['year'].map(cfg.is_partial)).all())
    ok = not outside and flag_ok
    return _row('Q6', 'Konsistensi temporal', 'critical', 'pass' if ok else 'fail',
                f'tahun di luar jendela={outside}; flag parsial konsisten={flag_ok}')


def q7_authenticity(cfg, gold):
    problems = []
    for col in FORBIDDEN_COLUMNS:
        if col in gold.columns:
            problems.append(f'kolom terlarang {col}')
    for col in REQUIRED_PROVENANCE:
        if col in gold.columns and gold[col].isna().any():
            problems.append(f'provenance kosong di {col}')
    counts = pd.to_numeric(gold['gbif_presence_count'], errors='coerce')
    if (counts < 0).any():
        problems.append('gbif_presence_count negatif')
    for col in FEATURE_COLUMNS:
        values = gold[col].dropna()
        if len(values) >= 50 and values.nunique() <= 1:
            problems.append(f'kolom konstan {col}')
    fine = ['ndvi_median', 'ndwi_median', 'elevation_mean', 'slope_mean']
    limit = cfg.get('quality.max_duplicate_rate', 0.3)
    for sid, part in gold.groupby('species_id'):
        sub = part[fine].dropna()
        if len(sub) >= 50 and sub.duplicated().mean() > limit:
            problems.append(f'duplikasi blok baris di {sid}')
    return _row('Q7', 'Anti-sintetis dan provenance', 'critical', 'fail' if problems else 'pass', '; '.join(problems))


def run_quality_gate(cfg, paths, gold, extra=None):
    log = get_logger()
    rows = [q1_structure(gold)]
    if rows[0]['status'] == 'pass':
        rows.extend([q2_ranges(cfg, gold), q3_completeness(cfg, gold), q5_spatial(paths, gold),
                     q6_temporal(cfg, gold), q7_authenticity(cfg, gold)])
    if extra is not None:
        rows.extend(extra)
    report = pd.DataFrame(rows)
    write_csv_atomic(report, paths.qc_report)
    for r in rows:
        log.info('%s %-40s %s %s', r['check_id'], r['name'], r['status'], r['detail'][:200])
    failed = report[(report['severity'] == 'critical') & (report['status'] == 'fail')]
    return report, failed.empty


def network_checks(cfg, paths, session, species, cov):
    from . import gbif as gbif_mod
    from . import gee_features
    rows = []
    grids = load_grid(paths)
    rec = gbif_mod.reconcile_counts(cfg, paths, session, species, grids)
    if rec.empty:
        rows.append(_row('Q4a', 'Rekonsiliasi jumlah GBIF', 'critical', 'skip', 'bronze GBIF kosong'))
    else:
        bad = rec[~rec['match']]
        listing = '; '.join(f"{r.species_id} {int(r.year)}: API {r.api_count} vs lokal {r.local_count}" for r in bad.itertuples())
        rows.append(_row('Q4a', 'Rekonsiliasi jumlah GBIF', 'critical', 'fail' if len(bad) else 'pass',
                         f'{len(bad)} dari {len(rec)} tahun tidak cocok. {listing}'.strip()))
    ver = gee_features.reverify(cfg, paths, cov, species)
    write_csv_atomic(ver, paths.reverify_report)
    if ver.empty:
        rows.append(_row('Q4b', 'Verifikasi ulang sampel GEE', 'critical', 'skip', 'tidak ada data untuk disampel'))
    else:
        bad = ver[ver['status'] == 'fail']
        total = int(ver['n_compared'].sum())
        rows.append(_row('Q4b', 'Verifikasi ulang sampel GEE', 'critical', 'fail' if len(bad) else 'pass',
                         f'{len(bad)} dari {len(ver)} perbandingan gagal; {total} nilai dibandingkan'))
    return rows