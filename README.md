# SDM Local Ingestion (Tahap 1)

Pipeline Python lokal untuk menarik data GBIF, Google Earth Engine, dan OpenStreetMap, merakit panel Gold, menjalankan Quality Gate, lalu mempublikasikan CSV/XLSX ke Google Drive.

## Setup

1. Pasang Python 3.10+ dan Google Drive for Desktop.
2. Buat environment dan pasang dependensi:
   - `python -m venv .venv`
   - Windows: `.venv\Scripts\pip install -r requirements.txt`
   - macOS/Linux: `.venv/bin/pip install -r requirements.txt`
3. Salin `.env.example` menjadi `.env` lalu isi `GEE_PROJECT`, `DRIVE_DIR` (folder Indo_Endemic_SDM_Project di Drive yang tersinkron), dan kredensial GBIF.
4. Jalankan `python -m sdm_ingest init` sekali untuk autentikasi Earth Engine.

## Menentukan AOI

Nama taman nasional di WDPA bisa berbeda dari nama umum. Cek kandidat lalu isi `wdpa_ids` di `config.yaml` bila hasil terlalu luas:

`python -m sdm_ingest aoi-search --query "Kerinci"`

## Menjalankan

- Backfill penuh: `python -m sdm_ingest run --mode backfill`
- Backfill satu spesies: `python -m sdm_ingest run --mode backfill --species badak_jawa`
- Periodik: `python -m sdm_ingest run --mode incremental`
- Tarik ulang tahun terakhir (revisi sumber): `python -m sdm_ingest run --mode refresh`
- Tahap tertentu saja: `python -m sdm_ingest run --stages probe,grid`
- Verifikasi ulang sampel ke sumber: `python -m sdm_ingest verify`
- Rilis GBIF ber-DOI: `python -m sdm_ingest gbif-download request` lalu `fetch --key <KEY>`
- Perubahan versi aset (misalnya Hansen baru): ubah `assets` di `config.yaml`, jalankan dengan `--accept-version-change`

Urutan tahap: probe, grid, gbif, osm, gee, silver, gold, qc, publish. Publish hanya berjalan bila Quality Gate lolos.

## Penjadwalan

- Windows: jalankan `scripts\register_tasks.ps1` di PowerShell. Opsi StartWhenAvailable membuat run yang terlewat dijalankan saat laptop menyala kembali.
- macOS/Linux: tambahkan ke crontab `0 9 * * 1 sh /path/ke/sdm_local/scripts/run_incremental.sh`

## Lokasi Output

Semua file kerja ada di `staging/`. Hasil terverifikasi disalin ke `DRIVE_DIR` dengan struktur 00_config, 01_bronze, 02_silver, 03_gold, dan _manifest. Colab membaca `_manifest/latest.json` untuk memeriksa checksum sebelum memakai data.
