import os
import re
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import eccodes
import numpy as np
import requests

from core.r2 import upload_files_parallel, upload_json
from core.render import (
    RegularLatLonRegridder,
    colorize_to_webp,
    export_contours_geojson,
)
from core.stations import (
    RegularGridStationSampler,
    build_station_catalog,
    upload_station_outputs,
)

# Birincil: GCS (hızlı, AWS SlowDown yok) | Yedekler: AWS & NOMADS
MIRRORS = [
    ("gcs", "https://storage.googleapis.com/global-forecast-system"),
    ("aws", "https://noaa-gfs-bdp-pds.s3.amazonaws.com"),
    ("nomads", "https://nomads.ncep.noaa.gov/pub/data/nccf/com/gfs/prod"),
]

DOMAINS = {
    "tr": {"bbox": [25.0, 35.0, 46.0, 43.0], "width": 1050, "height": 520},
    "eu": {"bbox": [-12.0, 32.0, 48.0, 66.0], "width": 1200, "height": 960},
}

CROP_BBOX = (-14.0, 30.0, 50.0, 68.0)

# ECMWF ile birebir aynı 10 günlük zaman ızgarası (53 adım)
STATION_STEPS = list(range(0, 121, 1)) + list(range(123, 385, 3))  # 209 adım (16 gün)
MAP_STEPS = (
    set(range(0, 49, 3))
    | set(range(54, 121, 6))
    | set(range(132, 241, 12))
    | set(range(264, 385, 24))
)

PL_LEVELS = (925, 850, 700, 500)
_THREAD_LOCAL = threading.local()


def _get_session() -> requests.Session:
    if not hasattr(_THREAD_LOCAL, "session"):
        s = requests.Session()
        s.headers.update({"User-Agent": "Kriyomet-Pipeline/2.0 (NOAA GFS Open Data)"})
        _THREAD_LOCAL.session = s
    return _THREAD_LOCAL.session


def _rel_path(run_dt: datetime, step: int, idx: bool = False) -> str:
    ymd = run_dt.strftime("%Y%m%d")
    hh = f"{run_dt.hour:02d}"
    suffix = ".idx" if idx else ""
    return f"gfs.{ymd}/{hh}/atmos/gfs.t{hh}z.pgrb2.0p25.f{step:03d}{suffix}"


def _http_get_with_fallback(mirrors: list[tuple[str, str]], rel_path: str, headers: dict | None = None) -> tuple[bytes, int]:
    sess = _get_session()
    last_err = None
    for name, base in mirrors:
        url = f"{base}/{rel_path}"
        for attempt in range(4):
            try:
                resp = sess.get(url, headers=headers, timeout=45)
                if resp.status_code in (200, 206):
                    return resp.content, resp.status_code
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(2 ** attempt)
                    continue
                last_err = RuntimeError(f"{name} HTTP {resp.status_code}: {url}")
                break
            except requests.RequestException as exc:
                last_err = exc
                time.sleep(2 ** attempt)
    raise RuntimeError(f"GFS indirme basarisiz ({rel_path}): {last_err}")


def detect_latest_completed_run() -> tuple[list[tuple[str, str]], datetime]:
    """Son 48 saatin 00/06/12/18Z run'ları içinde +384h (.idx) tamamlanmış en yenisini bulur."""
    now = datetime.now(timezone.utc)
    base_hour = (now.hour // 6) * 6
    latest_candidate = now.replace(hour=base_hour, minute=0, second=0, microsecond=0)
    candidates = [latest_candidate - timedelta(hours=6 * i) for i in range(8)]

    sess = _get_session()
    for name, base in MIRRORS:
        for run_dt in candidates:
            url = f"{base}/{_rel_path(run_dt, 384, idx=True)}"
            try:
                r = sess.head(url, timeout=15)
                if r.status_code == 200:
                    ordered = [(name, base)] + [m for m in MIRRORS if m[0] != name]
                    print(f"[GFS 0.25°] Kaynak: {name} | Run: {run_dt.strftime('%Y-%m-%d %H:%M UTC')}", flush=True)
                    return ordered, run_dt
            except requests.RequestException:
                continue
    raise RuntimeError("GFS 0.25° (+240h) tamamlanmis run bulunamadi.")


def _parse_gfs_idx(idx_text: str, step: int) -> list[tuple[str, int, int | None]]:
    """
    GFS .idx dosyasından yalnızca gerekli alanların (tag, start_byte, end_byte) listesini çıkarır.
    APCP için hem 0-N toplam hem de 3/6 saatlik kova formatını otomatik ayırır.
    """
    raw_entries = []
    for line in idx_text.splitlines():
        parts = line.strip().split(":")
        if len(parts) < 6:
            continue
        try:
            offset = int(parts[1])
        except ValueError:
            continue
        raw_entries.append((offset, parts[3], parts[4], parts[5]))

    selected: dict[str, tuple[int, int | None]] = {}
    apcp_candidates: list[tuple[int, int, int, int | None]] = []

    for i, (start, var, level, fcst) in enumerate(raw_entries):
        end = raw_entries[i + 1][0] - 1 if i + 1 < len(raw_entries) else None

        tag = None
        if var == "TMP" and level == "2 m above ground":
            tag = "t2m"
        elif var == "DPT" and level == "2 m above ground":
            tag = "td2m"
        elif var == "RH" and level == "2 m above ground":
            tag = "rh2m"
        elif var == "PRMSL" and level == "mean sea level":
            tag = "mslp"
        elif var == "UGRD" and level == "10 m above ground":
            tag = "u10"
        elif var == "VGRD" and level == "10 m above ground":
            tag = "v10"
        elif var == "GUST" and level == "surface":
            tag = "gust10"
        elif var == "HGT" and level == "surface" and step == 0:
            tag = "orog"
        elif var == "TCDC" and level.startswith("entire atmosphere"):
            # Anlık bulutluluğu ortalama bulutluluğa tercih et
            if "tcc" not in selected or "ave" not in fcst:
                selected["tcc"] = (start, end)
            continue
        elif var == "DSWRF" and level == "surface" and step > 0:
            tag = "swrad"
        elif var == "APCP" and level == "surface" and step > 0:
            m = re.search(r"(\d+)-(\d+)\s+hour\s+acc", fcst)
            if m:
                a, b = int(m.group(1)), int(m.group(2))
                if b == step:
                    apcp_candidates.append((a, b, start, end))
            continue
        elif level.endswith(" mb"):
            lv_str = level[:-3]
            if lv_str.isdigit() and int(lv_str) in PL_LEVELS:
                lv = int(lv_str)
                if var == "TMP":
                    tag = f"t{lv}"
                elif var == "HGT":
                    tag = f"gh{lv}"
                elif var == "RH":
                    tag = f"rh{lv}"

        if tag and tag not in selected:
            selected[tag] = (start, end)

    if apcp_candidates:
        # 0-step toplam birikim varsa doğrudan onu al; yoksa en dar kovayı (3s veya 6s) seç
        zero_based = [c for c in apcp_candidates if c[0] == 0]
        chosen = zero_based[0] if zero_based else min(apcp_candidates, key=lambda c: c[1] - c[0])
        a, b, start, end = chosen
        selected[f"apcp:{a}:{b}"] = (start, end)

    return [(tag, s, e) for tag, (s, e) in selected.items()]


def _decode_tagged_messages(tagged_msgs: list[tuple[str, bytes]]) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    west, south, east, north = CROP_BBOX
    lats_crop = lons_crop = lat_mask = lon_order = lon_mask = None
    fields: dict[str, np.ndarray] = {}

    for tag, raw_msg in tagged_msgs:
        gid = eccodes.codes_new_from_message(raw_msg)
        try:
            ni = int(eccodes.codes_get(gid, "Ni"))
            nj = int(eccodes.codes_get(gid, "Nj"))
            vals = eccodes.codes_get_values(gid).astype(np.float32)
            if eccodes.codes_get(gid, "bitmapPresent") == 1:
                missing = eccodes.codes_get(gid, "missingValue")
                vals[vals == missing] = np.nan
            arr = vals.reshape(nj, ni)

            lat1 = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
            lat2 = float(eccodes.codes_get(gid, "latitudeOfLastGridPointInDegrees"))
            flip_lat = lat1 > lat2

            if lats_crop is None:
                lon1 = float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
                di = float(eccodes.codes_get(gid, "iDirectionIncrementInDegrees"))

                lats_raw = np.linspace(lat1, lat2, nj, dtype=np.float64)
                lats_asc = lats_raw[::-1] if flip_lat else lats_raw

                lons_raw = (lon1 + np.arange(ni, dtype=np.float64) * di) % 360.0
                lons_180 = np.where(lons_raw > 180.0, lons_raw - 360.0, lons_raw)
                lon_order = np.argsort(lons_180)
                lons_asc = lons_180[lon_order]

                lat_mask = (lats_asc >= south) & (lats_asc <= north)
                lon_mask = (lons_asc >= west) & (lons_asc <= east)
                lats_crop = lats_asc[lat_mask]
                lons_crop = lons_asc[lon_mask]

            if flip_lat:
                arr = arr[::-1, :]
            arr = arr[:, lon_order]
            arr = arr[lat_mask, :][:, lon_mask]
            fields[tag] = arr
        finally:
            eccodes.codes_release(gid)

    return lats_crop, lons_crop, fields


def fetch_step(mirrors: list[tuple[str, str]], run_dt: datetime, step: int):
    idx_bytes, _ = _http_get_with_fallback(mirrors, _rel_path(run_dt, step, idx=True))
    records = _parse_gfs_idx(idx_bytes.decode("utf-8", errors="ignore"), step)
    records.sort(key=lambda x: x[1])

    # 256 KB'dan yakın byte aralıklarını tek HTTP Range isteğinde birleştir
    spans: list[tuple[int, int | None, list[tuple[str, int, int | None]]]] = []
    for tag, start, end in records:
        if spans and spans[-1][1] is not None and (start - spans[-1][1]) <= 256 * 1024:
            s_start, s_end, items = spans[-1]
            items.append((tag, start, end))
            new_end = None if end is None else max(s_end, end)
            spans[-1] = (s_start, new_end, items)
        else:
            spans.append((start, end, [(tag, start, end)]))

    grib_rel = _rel_path(run_dt, step, idx=False)
    tagged_msgs: list[tuple[str, bytes]] = []
    for s_start, s_end, items in spans:
        range_hdr = f"bytes={s_start}-" if s_end is None else f"bytes={s_start}-{s_end}"
        buf, status = _http_get_with_fallback(mirrors, grib_rel, headers={"Range": range_hdr})
        base_off = 0 if status == 200 else s_start
        for tag, start, end in items:
            rel_s = start - base_off
            rel_e = None if end is None else (end - base_off + 1)
            tagged_msgs.append((tag, buf[rel_s:rel_e]))

    lats, lons, fields = _decode_tagged_messages(tagged_msgs)
    return step, lats, lons, fields


def main():
    mirrors, run_dt = detect_latest_completed_run()
    run_iso = run_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    run_id = run_dt.strftime("%Y%m%d_%Hz")

    stations = build_station_catalog()
    n_st = len(stations)
    n_steps = len(STATION_STEPS)
    print(f"[GFS 0.25°] Katalog hazir: {n_st} konum (TR + EU)", flush=True)

    var_names = [
        "t2m", "td2m", "rh2m", "mslp", "precip", "w10", "wdir10", "gust10", "tcc", "swrad",
        "t925", "t850", "t700", "t500", "gh925", "gh850", "gh700", "gh500", "rh850", "rh700",
    ]
    series_by_var = {v: np.full((n_steps, n_st), np.nan, dtype=np.float32) for v in var_names}
    model_elev_m = np.full(n_st, np.nan, dtype=np.float32)

    regridders = None
    sampler = None
    tp_cum_all: dict[int, np.ndarray] = {}
    prev_tp_grid = None
    map_upload_queue: list[tuple[str, str, str, int]] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        batch_size = 8
        for start in range(0, n_steps, batch_size):
            batch_indices = list(range(start, min(start + batch_size, n_steps)))
            with ThreadPoolExecutor(max_workers=batch_size) as pool:
                futs = [pool.submit(fetch_step, mirrors, run_dt, STATION_STEPS[i]) for i in batch_indices]
                results = [f.result() for f in futs]

            for step_idx, (step, lats, lons, fields) in zip(batch_indices, results):
                if regridders is None:
                    regridders = {
                        name: RegularLatLonRegridder(lats, lons, cfg["bbox"], cfg["width"], cfg["height"])
                        for name, cfg in DOMAINS.items()
                    }
                    sampler = RegularGridStationSampler(lats, lons, stations)
                    print(f"[GFS 0.25°] Kirpilmis izgaralar hazir: {len(lats)}x{len(lons)}", flush=True)

                if step == 0 and "orog" in fields:
                    model_elev_m = sampler.sample(fields["orog"]).astype(np.float32)

                t2m_c = fields["t2m"] - 273.15
                td2m_c = fields["td2m"] - 273.15
                rh2m = np.clip(fields["rh2m"], 0.0, 100.0)
                mslp_hpa = fields["mslp"] / 100.0
                u10, v10 = fields["u10"], fields["v10"]
                w10_kmh = np.hypot(u10, v10) * 3.6
                wdir10 = (np.rad2deg(np.arctan2(-u10, -v10)) + 360.0) % 360.0

                # Birikimli yağış (APCP birimi kg/m^2 = mm)
                if step == 0:
                    tp_cum = np.zeros_like(t2m_c)
                    step_prec = np.zeros_like(t2m_c)
                else:
                    apcp_key = next((k for k in fields if k.startswith("apcp:")), None)
                    if apcp_key is not None:
                        _, a_str, _ = apcp_key.split(":")
                        a_hr = int(a_str)
                        apcp_val = np.maximum(0.0, fields[apcp_key])
                        if a_hr == 0:
                            tp_cum = apcp_val
                        elif a_hr in tp_cum_all:
                            tp_cum = tp_cum_all[a_hr] + apcp_val
                        else:
                            tp_cum = prev_tp_grid + apcp_val
                        step_prec = np.maximum(0.0, tp_cum - prev_tp_grid)
                    else:
                        tp_cum = prev_tp_grid.copy()
                        step_prec = np.zeros_like(t2m_c)

                prev_tp_grid = tp_cum
                tp_cum_all[step] = tp_cum.copy()

                # İstasyonları örnekle
                series_by_var["t2m"][step_idx] = sampler.sample(t2m_c)
                series_by_var["td2m"][step_idx] = sampler.sample(td2m_c)
                series_by_var["rh2m"][step_idx] = sampler.sample(rh2m)
                series_by_var["mslp"][step_idx] = sampler.sample(mslp_hpa)
                series_by_var["precip"][step_idx] = sampler.sample(step_prec)
                series_by_var["w10"][step_idx] = sampler.sample(w10_kmh)
                series_by_var["wdir10"][step_idx] = sampler.sample(wdir10)
                if "gust10" in fields:
                    series_by_var["gust10"][step_idx] = sampler.sample(fields["gust10"] * 3.6)
                if "tcc" in fields:
                    series_by_var["tcc"][step_idx] = sampler.sample(np.clip(fields["tcc"], 0.0, 100.0))
                if "swrad" in fields:
                    series_by_var["swrad"][step_idx] = sampler.sample(np.maximum(0.0, fields["swrad"]))
                elif step == 0:
                    series_by_var["swrad"][step_idx] = 0.0

                for lv in PL_LEVELS:
                    if f"t{lv}" in fields:
                        series_by_var[f"t{lv}"][step_idx] = sampler.sample(fields[f"t{lv}"] - 273.15)
                    if f"gh{lv}" in fields:
                        series_by_var[f"gh{lv}"][step_idx] = sampler.sample(fields[f"gh{lv}"])
                for lv in (850, 700):
                    if f"rh{lv}" in fields:
                        series_by_var[f"rh{lv}"][step_idx] = sampler.sample(np.clip(fields[f"rh{lv}"], 0.0, 100.0))

                # Harita çizimi
                if step in MAP_STEPS:
                    t850_c = fields["t850"] - 273.15
                    gh500_m = fields.get("gh500")
                    precip_24h = None
                    if step >= 24 and (step - 24) in tp_cum_all:
                        precip_24h = np.maximum(0.0, tp_cum_all[step] - tp_cum_all[step - 24])

                    for dom_name, reg in regridders.items():
                        prefix = f"v1/maps/gfs_025/{run_id}/{dom_name}"

                        p_t850 = os.path.join(tmpdir, f"{dom_name}_t850_f{step:03d}.webp")
                        colorize_to_webp(reg.apply(t850_c), "t850", p_t850)
                        map_upload_queue.append((p_t850, f"{prefix}/t850_f{step:03d}.webp", "image/webp", 21600))

                        p_t2m = os.path.join(tmpdir, f"{dom_name}_t2m_f{step:03d}.webp")
                        colorize_to_webp(reg.apply(t2m_c), "t2m", p_t2m)
                        map_upload_queue.append((p_t2m, f"{prefix}/t2m_f{step:03d}.webp", "image/webp", 21600))

                        p_mslp = os.path.join(tmpdir, f"{dom_name}_mslp_f{step:03d}.geojson")
                        export_contours_geojson(reg.apply(mslp_hpa), reg.lons, reg.lats, p_mslp, step=4, prop_name="hpa")
                        map_upload_queue.append((p_mslp, f"{prefix}/mslp_f{step:03d}.geojson", "application/geo+json", 21600))

                        if gh500_m is not None:
                            p_z500 = os.path.join(tmpdir, f"{dom_name}_z500_f{step:03d}.geojson")
                            export_contours_geojson(reg.apply(gh500_m / 10.0), reg.lons, reg.lats, p_z500, step=4, prop_name="dam")
                            map_upload_queue.append((p_z500, f"{prefix}/z500_f{step:03d}.geojson", "application/geo+json", 21600))

                        if precip_24h is not None:
                            p_prec = os.path.join(tmpdir, f"{dom_name}_precip_24h_f{step:03d}.webp")
                            colorize_to_webp(reg.apply(precip_24h), "precip_24h", p_prec)
                            map_upload_queue.append((p_prec, f"{prefix}/precip_24h_f{step:03d}.webp", "image/webp", 21600))

                # 24 saatten eski birikim ızgaralarını bellekten temizle
                for old_k in [k for k in tp_cum_all if k < step - 24]:
                    del tp_cum_all[old_k]

            print(f"[GFS 0.25°] Adim +{STATION_STEPS[batch_indices[-1]]:03d}h tamamlandi.", flush=True)

        print(f"[GFS 0.25°] {len(map_upload_queue)} harita dosyasi R2'ye yukleniyor...", flush=True)
        upload_files_parallel(map_upload_queue, max_workers=12)

        print("[GFS 0.25°] TR ilceleri + EU sehirleri R2'ye yukleniyor...", flush=True)
        station_meta = upload_station_outputs(
            model="gfs_025",
            run_iso=run_iso,
            run_id=run_id,
            steps_hours=STATION_STEPS,
            stations=stations,
            series_by_var=series_by_var,
            model_elev_m=model_elev_m,
            tmpdir=tmpdir,
        )

    sorted_map_steps = sorted(MAP_STEPS)
    manifest = {
        "schemaVersion": "1.0",
        "model": "gfs_025",
        "label": "NOAA GFS 0.25° (~25 km)",
        "runIso": run_iso,
        "runId": run_id,
        "updatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "domains": {
            k: {"bbox": v["bbox"], "crs": "EPSG:3857", "width": v["width"], "height": v["height"]}
            for k, v in DOMAINS.items()
        },
        "stepsHours": sorted_map_steps,
        "layers": {
            "t850": {"format": "webp", "unit": "°C", "steps": sorted_map_steps},
            "t2m": {"format": "webp", "unit": "°C", "steps": sorted_map_steps},
            "mslp": {"format": "geojson", "unit": "hPa", "steps": sorted_map_steps},
            "z500": {"format": "geojson", "unit": "dam", "steps": sorted_map_steps},
            "precip_24h": {"format": "webp", "unit": "mm", "steps": [h for h in sorted_map_steps if h >= 24]},
        },
        "pathTemplate": f"v1/maps/gfs_025/{run_id}/{{domain}}/{{layer}}_f{{step3}}.{{ext}}",
        "stations": {**station_meta, "stepsHours": STATION_STEPS},
        "attribution": "NOAA GFS Open Data (Public Domain) & GeoNames (CC BY 4.0)",
    }
    upload_json("v1/manifests/gfs_025.json", manifest, max_age=300)
    print(f"[GFS 0.25°] TAMAMLANDI! ({station_meta['stationCount']} nokta, {station_meta['groupCount']} grup)", flush=True)


if __name__ == "__main__":
    main()
