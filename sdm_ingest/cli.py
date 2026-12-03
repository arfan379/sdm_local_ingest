import argparse
from datetime import date

from .config import load_config
from .pipeline import ALL_STAGES, run_pipeline, run_verify


def _csv(value):
    return [v.strip() for v in value.split(',') if v.strip()] if value else None


def build_parser():
    parser = argparse.ArgumentParser(prog='sdm_ingest')
    parser.add_argument('--config', default=None)
    sub = parser.add_subparsers(dest='command', required=True)

    sub.add_parser('init')

    search = sub.add_parser('aoi-search')
    search.add_argument('--query', required=True)

    run = sub.add_parser('run')
    run.add_argument('--mode', choices=['backfill', 'incremental', 'refresh'], default='incremental')
    run.add_argument('--species', default=None)
    run.add_argument('--stages', default=None)
    run.add_argument('--since', default=None)
    run.add_argument('--until', default=None)
    run.add_argument('--force', action='store_true')
    run.add_argument('--accept-version-change', action='store_true')
    run.add_argument('--skip-network-qc', action='store_true')
    run.add_argument('--no-publish', action='store_true')
    run.add_argument('--groups', default=None)

    verify = sub.add_parser('verify')
    verify.add_argument('--species', default=None)

    feas = sub.add_parser('feasibility')
    feas.add_argument('--species', default=None)

    screen = sub.add_parser('screen')
    screen.add_argument('--names', default=None)
    screen.add_argument('--years', default=None)
    screen.add_argument('--max-uncertainty', type=int, default=None)

    where = sub.add_parser('where')
    where.add_argument('--names', required=True)
    where.add_argument('--years', default=None)
    where.add_argument('--max-uncertainty', type=int, default=None)

    ds = sub.add_parser('datasets')
    ds.add_argument('--species', required=True)
    ds.add_argument('--reason', default='no_uncertainty')

    sub.add_parser('osm-check')

    diag = sub.add_parser('diagnose')
    diag.add_argument('--species', required=True)
    diag.add_argument('--year', type=int, default=2020)

    dl = sub.add_parser('gbif-download')
    dl.add_argument('action', choices=['request', 'fetch'])
    dl.add_argument('--key', default=None)
    dl.add_argument('--species', default=None)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)

    if args.command == 'init':
        from .config import Paths
        from .gee_client import init_ee
        cfg.require_env(need_drive=True)
        Paths(cfg).ensure()
        init_ee(cfg, interactive=True)
        print('inisialisasi selesai')
        return 0

    if args.command == 'aoi-search':
        from .aoi_grid import list_candidates
        from .gee_client import init_ee
        cfg.require_env()
        init_ee(cfg)
        frame = list_candidates(cfg, args.query)
        print(frame.to_string(index=False) if not frame.empty else 'tidak ada hasil')
        return 0

    if args.command == 'run':
        if args.since:
            cfg.start_date = date.fromisoformat(args.since)
        if args.until:
            cfg.end_date = date.fromisoformat(args.until)
        stages = _csv(args.stages)
        if stages:
            unknown = [s for s in stages if s not in ALL_STAGES]
            if unknown:
                raise SystemExit(f'tahap tidak dikenal: {unknown}')
        return run_pipeline(
            cfg, mode=args.mode, species_ids=_csv(args.species), stages=stages, force=args.force,
            accept_version_change=args.accept_version_change, skip_network_qc=args.skip_network_qc,
            publish_enabled=not args.no_publish, groups=_csv(args.groups),
        )

    if args.command == 'verify':
        return run_verify(cfg, _csv(args.species))

    if args.command == 'feasibility':
        from .aoi_grid import load_grid
        from .config import Paths
        from .gbif import build_silver, uncertainty_summary
        from .state import Watermark
        from .utils import new_run_id, read_csv_typed, setup_logging
        paths = Paths(cfg)
        paths.ensure()
        setup_logging(paths.logs, new_run_id())
        chosen = cfg.select_species(_csv(args.species))
        build_silver(cfg, paths, chosen, load_grid(paths), Watermark(paths.watermark))
        print(read_csv_typed(paths.species_reference).to_string(index=False))
        print(uncertainty_summary(paths, chosen).to_string(index=False))
        audit = read_csv_typed(paths.gbif_audit)
        if not audit.empty:
            print(audit.to_string(index=False))
        return 0

    if args.command == 'screen':
        from .gbif import make_session, screen_names
        names = [n.strip() for n in args.names.split(';') if n.strip()] if args.names else [
            n for sp in cfg.species for n in sp['gbif_names']]
        years = tuple(int(y) for y in args.years.split(',')) if args.years else (cfg.start_date.year, cfg.last_panel_year())
        limit = args.max_uncertainty or cfg.get('gbif.max_uncertainty_m', 1000)
        print(screen_names(cfg, make_session(), names, years, limit).to_string(index=False))
        return 0

    if args.command == 'where':
        from .aoi_grid import count_by_protected_area
        from .gbif import cluster_bins, make_session, precise_points
        from .gee_client import init_ee
        cfg.require_env()
        init_ee(cfg)
        years = tuple(int(y) for y in args.years.split(',')) if args.years else (cfg.start_date.year, cfg.last_panel_year())
        limit = args.max_uncertainty or cfg.get('gbif.max_uncertainty_m', 1000)
        session = make_session()
        for name in [n.strip() for n in args.names.split(';') if n.strip()]:
            points = precise_points(cfg, session, name, years, limit)
            print(f'\n{name}: {len(points)} rekaman presisi')
            if points.empty:
                continue
            print(count_by_protected_area(cfg, points).head(10).to_string(index=False))
            print('sebaran per sel 0.25 derajat (batas barat-selatan-timur-utara untuk bbox):')
            print(cluster_bins(points).head(10).to_string(index=False))
        return 0

    if args.command == 'datasets':
        from .aoi_grid import load_grid
        from .config import Paths
        from .gbif import make_session, reject_sources
        paths = Paths(cfg)
        session = make_session()
        for spec in cfg.select_species(_csv(args.species)):
            grid = load_grid(paths, spec['id'])
            print(f"\n{spec['id']} ({args.reason})")
            print(reject_sources(cfg, paths, session, spec, grid, args.reason).to_string(index=False))
        return 0

    if args.command == 'diagnose':
        from .config import Paths
        from .coverage import Coverage, load_availability
        from .gee_client import init_ee
        from .gee_features import diagnose
        cfg.require_env()
        init_ee(cfg)
        paths = Paths(cfg)
        rows, out, info = diagnose(cfg, paths, Coverage(cfg, load_availability(paths)), args.species, args.year)
        print(rows.to_string(index=False))
        for group, frame in out.items():
            print(f'\n[{group}]')
            print(frame.to_string(index=False))
        print('\nSumber:')
        for key, value in info.items():
            print(f'  {key}: {value}')
        return 0

    if args.command == 'osm-check':
        from .osm import _fetch_ohsome_tile, road_filter
        frame = _fetch_ohsome_tile(cfg, (119.85, -8.52, 119.90, -8.47), road_filter(cfg), '2019-01-01')
        print(f'berhasil: {len(frame)} fitur jalan pada 2019-01-01 di sekitar Labuan Bajo')
        return 0

    if args.command == 'gbif-download':
        from .config import Paths
        from .gbif import fetch_download, request_download
        cfg.require_env()
        paths = Paths(cfg)
        paths.ensure()
        if args.action == 'request':
            key = request_download(cfg, paths, cfg.select_species(_csv(args.species)))
            print(f'download diminta: {key}')
            return 0
        status, doi, target = fetch_download(cfg, paths, args.key)
        print(f'status={status} doi={doi} file={target}')
        return 0
    return 1
