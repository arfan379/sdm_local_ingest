import os
import shutil
from pathlib import Path

import pandas as pd
from openpyxl.utils import get_column_letter

from .dictionary import DICTIONARY
from .utils import count_csv_rows, get_logger, read_csv_typed, sha256_file, utcnow_iso, write_json_atomic

SUMMARY_COLUMNS = ['species_id', 'year', 'n_hex', 'mean_ndvi', 'mean_forest_loss_pct', 'mean_pop_density',
                   'sum_presence_count', 'hex_with_presence']


def build_summary(gold):
    g = gold.copy()
    g['presence_flag'] = (pd.to_numeric(g['gbif_presence_count'], errors='coerce') > 0).astype(int)
    agg = g.groupby(['species_id', 'year']).agg(
        n_hex=('h3_index', 'count'),
        mean_ndvi=('ndvi_median', 'mean'),
        mean_forest_loss_pct=('forest_loss_pct', 'mean'),
        mean_pop_density=('pop_density', 'mean'),
        sum_presence_count=('gbif_presence_count', lambda s: pd.to_numeric(s, errors='coerce').sum()),
        hex_with_presence=('presence_flag', 'sum'),
    ).reset_index()
    return agg[SUMMARY_COLUMNS]


def write_summary_xlsx(gold, qc, path):
    summary = build_summary(gold)
    dictionary = pd.DataFrame(DICTIONARY, columns=['kolom', 'tipe', 'deskripsi', 'sumber'])
    species = sorted(summary['species_id'].unique())
    tmp = Path(str(path) + '.tmp')
    with pd.ExcelWriter(tmp, engine='openpyxl') as writer:
        dictionary.to_excel(writer, sheet_name='Data_Dictionary', index=False)
        qc.to_excel(writer, sheet_name='QC_Audit', index=False)
        summary.to_excel(writer, sheet_name='Summary_Species_Year', index=False)
        wb = writer.book
        ws = wb.create_sheet('Totals')
        ws.append(['species_id', 'total_hex_tahun', 'mean_ndvi', 'mean_forest_loss_pct', 'total_presence_count', 'total_hex_with_presence'])
        last = len(summary) + 1
        for i, sid in enumerate(species, start=2):
            ws.append([
                sid,
                f'=SUMIFS(Summary_Species_Year!$C$2:$C${last},Summary_Species_Year!$A$2:$A${last},A{i})',
                f'=AVERAGEIFS(Summary_Species_Year!$D$2:$D${last},Summary_Species_Year!$A$2:$A${last},A{i})',
                f'=AVERAGEIFS(Summary_Species_Year!$E$2:$E${last},Summary_Species_Year!$A$2:$A${last},A{i})',
                f'=SUMIFS(Summary_Species_Year!$G$2:$G${last},Summary_Species_Year!$A$2:$A${last},A{i})',
                f'=SUMIFS(Summary_Species_Year!$H$2:$H${last},Summary_Species_Year!$A$2:$A${last},A{i})',
            ])
        end = len(species) + 2
        ws.append(['TOTAL', f'=SUM(B2:B{end - 1})', None, None, f'=SUM(E2:E{end - 1})', f'=SUM(F2:F{end - 1})'])
        for sheet in wb.worksheets:
            for idx, col in enumerate(sheet.columns, start=1):
                width = max((len(str(c.value)) for c in col if c.value is not None), default=10)
                sheet.column_dimensions[get_column_letter(idx)].width = min(max(width + 2, 12), 80)
    os.replace(tmp, path)


def write_reference_xlsx(paths, path):
    ref = read_csv_typed(paths.species_reference)
    tmp = Path(str(path) + '.tmp')
    with pd.ExcelWriter(tmp, engine='openpyxl') as writer:
        ref.to_excel(writer, sheet_name='Species_Reference', index=False)
        grid = read_csv_typed(paths.base_grid)
        if not grid.empty:
            zones = grid.groupby(['species_id', 'zone_type']).size().reset_index(name='n_hex')
            zones.to_excel(writer, sheet_name='Grid_Zones', index=False)
    os.replace(tmp, path)


def file_plan(paths):
    plan = [(paths.gold_csv, '03_gold/gold_species_panel.csv'),
            (paths.gold_xlsx, '03_gold/gold_species_panel_summary.xlsx'),
            (paths.base_grid, '02_silver/h3_base_grid.csv'),
            (paths.gee_silver, '02_silver/gee_features_annual.csv'),
            (paths.osm_silver, '02_silver/osm_proximity_annual.csv'),
            (paths.gbif_silver, '02_silver/gbif_hex_year.csv'),
            (paths.gbif_audit, '02_silver/gbif_filter_audit.csv')]
    for f in sorted(paths.bronze_gbif.glob('occurrences_*.csv')):
        plan.append((f, f'01_bronze/gbif/{f.name}'))
    for f in sorted(paths.bronze_osm.glob('osm_proximity_*.csv')):
        plan.append((f, f'01_bronze/osm/{f.name}'))
    for f in sorted(paths.bronze_gee.glob('*.csv')):
        plan.append((f, f'01_bronze/gee/{f.name}'))
    for f in (paths.watermark, paths.run_log, paths.availability_log, paths.qc_report, paths.pinned_assets,
              paths.grid_meta, paths.reverify_report, paths.gbif_downloads):
        if f.exists():
            plan.append((f, f'_manifest/{f.name}'))
    return plan


def copy_verified(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + '.tmp')
    shutil.copy2(src, tmp)
    if sha256_file(tmp) != sha256_file(src):
        tmp.unlink()
        raise RuntimeError(f'checksum tidak cocok setelah menyalin {src.name}')
    os.replace(tmp, dst)


def publish(cfg, paths, gold, qc, run_id):
    log = get_logger()
    drive = cfg.drive_dir
    if drive is None or not drive.exists():
        raise RuntimeError('DRIVE_DIR tidak ada atau belum disinkronkan')
    write_summary_xlsx(gold, qc, paths.gold_xlsx)
    reference = paths.manifest / 'species_reference_table.xlsx'
    write_reference_xlsx(paths, reference)
    plan = [item for item in file_plan(paths) if item[0].exists()] + [(reference, '00_config/species_reference_table.xlsx'),
                               (cfg.root / 'config.yaml', '00_config/config.yaml')]
    files = {}
    for src, rel in plan:
        dst = drive / rel
        copy_verified(src, dst)
        entry = {'sha256': sha256_file(dst), 'bytes': dst.stat().st_size}
        if dst.suffix == '.csv':
            entry['rows'] = count_csv_rows(dst)
        files[rel] = entry
        log.info('publish %s', rel)
    manifest = {
        'published_utc': utcnow_iso(),
        'run_id': run_id,
        'config_hash': cfg.config_hash(),
        'window': {'start': cfg.start_date.isoformat(), 'end': cfg.end_date.isoformat(), 'years': cfg.years()},
        'gold': {
            'rows': int(len(gold)),
            'species': sorted(gold['species_id'].unique().tolist()),
            'sha256': files['03_gold/gold_species_panel.csv']['sha256'],
        },
        'files': files,
    }
    write_json_atomic(manifest, drive / '_manifest' / 'latest.json')
    log.info('publish selesai: %d file', len(files))
    return manifest
