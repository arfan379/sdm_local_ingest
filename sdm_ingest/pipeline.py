import time
from datetime import date

from filelock import FileLock, Timeout

from .config import Paths
from .coverage import Coverage, load_availability
from .state import RunLog, Watermark
from .utils import get_logger, new_run_id, read_csv_typed, setup_logging, utcnow_iso

ALL_STAGES = ['probe', 'grid', 'gbif', 'osm', 'gee', 'silver', 'gold', 'qc', 'publish']


def run_pipeline(cfg, mode='incremental', species_ids=None, stages=None, force=False,
                 accept_version_change=False, skip_network_qc=False, publish_enabled=True, groups=None):
    from . import aoi_grid, gbif, gee_features, gold as gold_mod, osm, probe, publish as publish_mod, quality
    from .gee_client import init_ee

    cfg.require_env(need_drive='publish' in (stages or ALL_STAGES) and publish_enabled)
    paths = Paths(cfg)
    paths.ensure()
    run_id = new_run_id()
    setup_logging(paths.logs, run_id)
    log = get_logger()
    stages = stages or ALL_STAGES
    if not publish_enabled and 'publish' in stages:
        stages = [s for s in stages if s != 'publish']
    species = cfg.select_species(species_ids)
    lock = FileLock(str(paths.lock), timeout=0)
    runlog = RunLog(paths.run_log)
    try:
        lock.acquire()
    except Timeout:
        raise SystemExit('run lain sedang berjalan')
    try:
        log.info('run %s mode=%s tahun=%s..%s spesies=%s', run_id, mode, cfg.start_date.year, cfg.last_panel_year(),
                 [s['id'] for s in species])
        log.info('menghubungkan ke Earth Engine')
        init_ee(cfg)
        log.info('Earth Engine terhubung')
        wm = Watermark(paths.watermark)
        session = gbif.make_session()
        state = {'avail': load_availability(paths), 'gold': None, 'qc': None, 'qc_ok': True}

        def stage(name, fn):
            if name not in stages:
                return
            started = time.time()
            stamp = utcnow_iso()
            log.info('tahap %s dimulai', name)
            try:
                fn()
                status, detail = 'ok', ''
                log.info('tahap %s selesai dalam %.0f detik', name, time.time() - started)
            except Exception as exc:
                runlog.append(run_id=run_id, stage=name, status='failed', started_utc=stamp,
                              finished_utc=utcnow_iso(), seconds=round(time.time() - started, 1),
                              detail=f'{type(exc).__name__}: {exc}'[:500])
                log.exception('tahap %s gagal', name)
                raise
            runlog.append(run_id=run_id, stage=name, status=status, started_utc=stamp, finished_utc=utcnow_iso(),
                          seconds=round(time.time() - started, 1), detail=detail)

        def do_probe():
            state['avail'] = probe.run_probe(cfg, paths, run_id, session, species, accept_version_change)

        def do_grid():
            aoi_grid.ensure_grids(cfg, paths, species, force=force and mode == 'backfill')

        def do_gbif():
            grids = aoi_grid.load_grid(paths)
            for spec in species:
                g = grids[grids['species_id'] == spec['id']]
                gbif.ingest_species(cfg, paths, wm, session, spec, g, mode, run_id, force)

        def do_osm():
            osm.ingest(cfg, paths, wm, species, mode, run_id, force)

        def do_gee():
            cov = Coverage(cfg, state['avail'])
            gee_features.ingest(cfg, paths, wm, cov, species, mode, run_id, force, groups)

        def do_silver():
            cov = Coverage(cfg, state['avail'])
            grids = aoi_grid.load_grid(paths)
            gbif.build_silver(cfg, paths, species, grids, wm)
            osm.build_silver(cfg, paths, species)
            gee_features.build_silver(cfg, paths, species, cov)

        def do_gold():
            state['gold'] = gold_mod.build_gold(cfg, paths, species, wm, run_id)

        def do_qc():
            gold = state['gold']
            if gold is None:
                gold = read_csv_typed(paths.gold_csv)
                state['gold'] = gold
            extra = None
            if not skip_network_qc:
                cov = Coverage(cfg, state['avail'])
                extra = quality.network_checks(cfg, paths, session, species, cov)
            state['qc'], state['qc_ok'] = quality.run_quality_gate(cfg, paths, gold, extra)
            if not state['qc_ok']:
                raise RuntimeError('Quality Gate gagal; publish dibatalkan. Lihat manifest/qc_report.csv')

        def do_publish():
            gold = state['gold'] if state['gold'] is not None else read_csv_typed(paths.gold_csv)
            qc = state['qc'] if state['qc'] is not None else read_csv_typed(paths.qc_report)
            publish_mod.publish(cfg, paths, gold, qc, run_id)

        stage('probe', do_probe)
        stage('grid', do_grid)
        stage('gbif', do_gbif)
        stage('osm', do_osm)
        stage('gee', do_gee)
        stage('silver', do_silver)
        stage('gold', do_gold)
        stage('qc', do_qc)
        stage('publish', do_publish)
        log.info('run %s selesai', run_id)
        return 0
    finally:
        lock.release()


def run_verify(cfg, species_ids=None):
    from . import gee_features, quality
    from .gbif import make_session
    from .gee_client import init_ee

    cfg.require_env()
    paths = Paths(cfg)
    paths.ensure()
    run_id = new_run_id()
    setup_logging(paths.logs, run_id)
    init_ee(cfg)
    species = cfg.select_species(species_ids)
    cov = Coverage(cfg, load_availability(paths))
    rows = quality.network_checks(cfg, paths, make_session(), species, cov)
    for r in rows:
        get_logger().info('%s %s %s', r['check_id'], r['status'], r['detail'])
    return 0 if all(r['status'] != 'fail' for r in rows) else 1
