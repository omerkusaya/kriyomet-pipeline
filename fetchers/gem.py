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

BASE_HOST = "https://dd.weather.gc.ca"

DOMAINS = {
    "tr": {"bbox": [25.0, 35.0, 46.0, 43.0], "width": 1050, "height": 520},
    "eu": {"bbox": [-12.0, 32.0, 48.0, 66.0], "width": 1200, "height": 960},
}

CROP_BBOX = (-14.0, 30.0, 50.0, 68.0)

# ECMWF & GFS ile birebir aynı 10 günlük zaman ızgarası (53 adım)
STATION_STEPS = list(range(0, 73, 3)) + list(range(78, 241, 6))
MAP_STEPS = {0, 6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72, 84, 96, 108, 120, 144, 168, 192, 216, 240}

PL_LEVELS = (925, 850, 700, 500)
_THREAD_LOCAL = threading.local()

# 2026 MSC Datamart dosya adlarını dinamik eşleyen desenler (değişikliklere dayanıklı)
VAR_PATTERNS = {
    "t2m": [r"^AirTemp_AGL-2m$", r"^TMP_TGL_2$"],
    "td2m": [r"^DewPoint.*_AGL-2m$", r"^DPT_TGL_2$"],
    "rh2m": [r"^RelHum_AGL-2m$", r"^RH_TGL_2$"],
    "mslp": [r"^Pres.*_MSL$", r"^SeaLevel.*$", r"^PRMSL_MSL_0$"],
    "u10": [r"^WindU_AGL-10m$", r"^UGRD_TGL_10$"],
    "v10": [r"^WindV_AGL-10m$", r"^VGRD_TGL_10$"],
    "w10": [r"^WindSpeed_AGL-10m$", r"^WIND_TGL_10$"],
    "wdir10": [r"^WindDir_AGL-10m$", r"^WDIR_TGL_10$"],
    "gust10": [r"^WindGust.*_AGL-10m$", r"^.*Gust.*_Sfc$", r"^GUST_.*$"],
    "precip": [r"^TotalPrecip.*_Sfc$", r"^PrecipAccum.*_Sfc$", r"^APCP_SFC_0$"],
    "tcc": [r"^TotalCloudCover.*$", r"^CloudCover.*_Sfc$", r"^TCDC_SFC_0$"],
    "swrad": [r"^DownwardShortWave.*$", r"^Solar.*_Sfc$", r"^DSWRF_SFC_0$"],
    "orog": [r"^GeopotentialHeight_Sfc$", r"^SurfaceGeo.*$", r"^HGT_SFC_0$"],
}
for _lv in PL_LEVELS:
    _l4 = f"{_lv:04d}"
    VAR_PATTERNS[f"t{_lv}"] = [rf"^AirTemp_IsbL-{_l4}$", rf"^TMP_ISBL_{_lv}$"]
    VAR_PATTERNS[f"gh{_lv}"] = [rf"^GeopotentialHeight_IsbL-{_l4}$", rf"^HGT_ISBL_{_lv}$"]
for _lv in (850, 700):
    _l4 = f"{_lv:04d}"
    VAR_PATTERNS[f"rh{_lv}"] = [rf"^RelHum_IsbL-{_l4}$", rf"^RH_ISBL_{_lv}$"]


def _get_session() -> requests.Session:
    if not hasattr(_THREAD_LOCAL, "session"):
        s = requests.Session()
        s.headers.update({"User-Agent": "Kriyomet-Pipeline/2.0 (ECCC MSC Open Data)"})
        _THREAD_LOCAL.session = s
    return _THREAD_LOCAL.session


def _http_get(url: str, timeout: int = 45) -> bytes | None:
    sess = _get_session()
    for attempt in range(4):
        try:
            resp = sess.get(url, timeout=timeout)
            if resp.status_code == 200:
                return resp.content
            if resp.status_code == 404:
                return None
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt)
                continue
            return None
        except requests.RequestException:
            time.sleep(2 ** attempt)
    return None


def _list_grib_files(dir_url: str) -> list[str]:
    raw = _http_get(dir_url, timeout=30)
    if not raw:
        return []
    return re.findall(r'href="([^"]+\.grib2)"', raw.decode("utf-8", errors="ignore"))


def detect_latest_completed_run() -> tuple[datetime, str, dict[str, str]]:
    """
    Tarihli arşiv (/YYYYMMDD/WXO-DD/model_gdps/15km/{HH}/) üzerinden +240h tamamlanmış en yeni
    00Z veya 12Z GDPS run'ını bulur ve mevcut değişken dosya adlarını otomatik keşfeder.
    """
    now = datetime.now(timezone.utc)
    base_hour = 12 if now.hour >= 12 else 0
    latest_candidate = now.replace(hour=base_hour, minute=0, second=0, microsecond=0)
    candidates = [latest_candidate - timedelta(hours=12 * i) for i in range(6)]

    for run_dt in candidates:
        ymd = run_dt.strftime("%Y%m%d")
        hh = f"{run_dt.hour:02d}"
        base_dir = f"{BASE_HOST}/{ymd}/WXO-DD/model_gdps/15km/{hh}"

        files_240 = _list_grib_files(f"{base_dir}/240/")
        if len(files_240) < 10:
            continue

        # 000 ve 006 klasörlerinden tam dosya adı şablonlarını keşfet
        files_000 = _list_grib_files(f"{base_dir}/000/")
        files_006 = _list_grib_files(f"{base_dir}/006/")
        sample_files = files_006 + files_000

        token_to_template: dict[str, str] = {}
        prefix = f"{ymd}T{hh}Z_MSC_GDPS_"
        for fn in sample_files:
            m = re.match(rf"^{re.escape(prefix)}(.+)_(LatLon0\.15_PT)\d+H\.grib2$", fn)
            if m:
                token = m.group(1)
                token_to_template[token] = f"{prefix}{token}_LatLon0.15_PT{{step3}}H.grib2"

        discovered: dict[str, str] = {}
        for logical, patterns in VAR_PATTERNS.items():
            for pat in patterns:
                hit = next((tok for tok in token_to_template if re.match(pat, tok, re.I)), None)
                if hit:
                    discovered[logical] = token_to_template[hit]
                    break

        if {"t2m", "mslp", "t850"}.issubset(discovered.keys()):
            print(f"[GEM 0.15°] Run: {run_dt.strftime('%Y-%m-%d %H:%M UTC')} | Bulunan alanlar ({len(discovered)}): {sorted(discovered.keys())}", flush=True)
            return run_dt, base_dir, discovered

    raise RuntimeError("ECCC GEM GDPS 0.15° (+240h) tamamlanmis run bulunamadi.")


def _decode_single_grib(raw_msg: bytes, crop_cache: dict) -> tuple[np.ndarray, str]:
    gid = eccodes.codes_new_from_message(raw_msg)
    try:
        units = eccodes.codes_get(gid, "units")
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

        if "lats" not in crop_cache:
            west, south, east, north = CROP_BBOX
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
            crop_cache["lats"] = lats_asc[lat_mask]
            crop_cache["lons"] = lons_asc[lon_mask]
            crop_cache["lon_order"] = lon_order
            crop_cache["lat_mask"] = lat_mask
            crop_cache["lon_mask"] = lon_mask

        if flip_lat:
            arr = arr[::-1, :]
        arr = arr[:, crop_cache["lon_order"]]
        arr = arr[crop_cache["lat_mask"], :][:, crop_cache["lon_mask"]]
        return arr, units
    finally:
        eccodes.codes_release(gid)


def fetch_step(base_dir: str, templates: dict[str, str], step: int) -> tuple[int, dict, dict[str, tuple[np.ndarray, str]]]:
    step3 = f"{step:03d}"
    keys_for_step = [
        k for k in templates
        if not (k == "orog" and step != 0)
        and not (k in ("precip", "swrad") and step == 0)
    ]

    def _get_one(k: str):
        fname = templates[k].format(step3=step3)
        raw = _http_get(f"{base_dir}/{step3}/{fname}")
        return k, raw

    raw_results: list[tuple[str, bytes | None]] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_get_one, k) for k in keys_for_step]
        for f in futs:
            raw_results.append(f.result())

    crop_cache: dict = {}
    fields: dict[str, tuple[np.ndarray, str]] = {}
    for k, raw in raw_results:
        if raw is not None:
            fields[k] = _decode_single_grib(raw, crop_cache)
    return step, crop_cache, fields


def _to_celsius(arr: np.ndarray) -> np.ndarray:
    return arr - 273.15 if float(np.nanmedian(arr)) > 150.0 else arr


def _compute_rh(t_c: np.ndarray, td_c: np.ndarray) -> np.ndarray:
    rh = 100.0 * np.exp((17.625 * td_c) / (243.04 + td_c) - (17.625 * t_c) / (243.04 + t_c))
    return np.clip(rh, 0.0, 100.0).astype(np.float32)


def _compute_td(t_c: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    rh_safe = np.clip(rh_pct, 1.0, 100.0) / 100.0
    gamma = np.log(rh_safe) + (17.625 * t_c) / (243.04 + t_c)
    return ((243.04 * gamma) / (17.625 - gamma)).astype(np.float32)


def main():
    run_dt, base_dir, templates = detect_latest_completed_run()
    run_iso = run_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    run_id = run_dt.strftime("%Y%m%d_%Hz")

    stations = build_station_catalog()
    n_st = len(stations)
    n_steps = len(STATION_STEPS)
    print(f"[GEM 0.15°] Katalog hazir: {n_st} konum (TR + EU)", flush=True)

    var_names = [
        "t2m", "td2m", "rh2m", "mslp", "precip", "w10", "wdir10", "gust10", "tcc", "swrad",
        "t925", "t850", "t700", "t500", "gh925", "gh850", "gh700", "gh500", "rh850", "rh700",
    ]
    series_by_var = {v: np.full((n_steps, n_st), np.nan, dtype=np.float32) for v in var_names}
    model_elev_m = np.full(n_st, np.nan, dtype=np.float32)

    regridders = None
    sampler = None
    tp_cum_cache: dict[int, np.ndarray] = {}
    prev_tp_grid = None
    prev_sw_grid = None
    prev_step = 0
    map_upload_queue: list[tuple[str, str, str, int]] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        # Her adım kendi içinde 6 iş parçacığıyla indiği için 2 adımı paralel yürüt (toplam ~12 eşzamanlı istek)
        batch_size = 2
        for start in range(0, n_steps, batch_size):
            batch_indices = list(range(start, min(start + batch_size, n_steps)))
            with ThreadPoolExecutor(max_workers=batch_size) as pool:
                futs = [pool.submit(fetch_step, base_dir, templates, STATION_STEPS[i]) for i in batch_indices]
                results = [f.result() for f in futs]

            for step_idx, (step, crop_cache, fields) in zip(batch_indices, results):
                if regridders is None:
                    lats, lons = crop_cache["lats"], crop_cache["lons"]
                    regridders = {
                        name: RegularLatLonRegridder(lats, lons, cfg["bbox"], cfg["width"], cfg["height"])
                        for name, cfg in DOMAINS.items()
                    }
                    sampler = RegularGridStationSampler(lats, lons, stations)
                    print(f"[GEM 0.15°] Kirpilmis izgaralar hazir: {len(lats)}x{len(lons)}", flush=True)

                if step == 0 and "orog" in fields:
                    orog_arr, orog_u = fields["orog"]
                    if "s**-2" in orog_u or float(np.nanmax(orog_arr)) > 15000.0:
                        orog_arr = orog_arr / 9.80665
                    model_elev_m = sampler.sample(orog_arr).astype(np.float32)

                t2m_c = _to_celsius(fields["t2m"][0])
                mslp_raw = fields["mslp"][0]
                mslp_hpa = mslp_raw / 100.0 if float(np.nanmedian(mslp_raw)) > 5000.0 else mslp_raw

                # Nem / Çiğ Noktası (biri eksikse diğerinden türet)
                if "td2m" in fields and "rh2m" in fields:
                    td2m_c = _to_celsius(fields["td2m"][0])
                    rh2m = np.clip(fields["rh2m"][0], 0.0, 100.0)
                elif "td2m" in fields:
                    td2m_c = _to_celsius(fields["td2m"][0])
                    rh2m = _compute_rh(t2m_c, td2m_c)
                elif "rh2m" in fields:
                    rh2m = np.clip(fields["rh2m"][0], 0.0, 100.0)
                    td2m_c = _compute_td(t2m_c, rh2m)
                else:
                    td2m_c = np.full_like(t2m_c, np.nan)
                    rh2m = np.full_like(t2m_c, np.nan)

                # 10m Rüzgar (U/V veya Speed/Dir)
                if "u10" in fields and "v10" in fields:
                    u10, v10 = fields["u10"][0], fields["v10"][0]
                    w10_kmh = np.hypot(u10, v10) * 3.6
                    wdir10 = (np.rad2deg(np.arctan2(-u10, -v10)) + 360.0) % 360.0
                elif "w10" in fields:
                    w10_kmh = fields["w10"][0] * 3.6
                    wdir10 = fields["wdir10"][0] if "wdir10" in fields else np.full_like(t2m_c, np.nan)
                else:
                    w10_kmh = np.full_like(t2m_c, np.nan)
                    wdir10 = np.full_like(t2m_c, np.nan)

                # Birikimli yağış (GDPS PT000H'den itibaren toplam kg/m^2 = mm)
                if step == 0:
                    tp_cum = np.zeros_like(t2m_c)
                    step_prec = np.zeros_like(t2m_c)
                    swrad = np.zeros_like(t2m_c)
                    prev_sw_grid = np.zeros_like(t2m_c)
                else:
                    if "precip" in fields:
                        p_arr, p_u = fields["precip"]
                        tp_cum = p_arr * 1000.0 if p_u == "m" else p_arr
                        step_prec = np.maximum(0.0, tp_cum - prev_tp_grid)
                    else:
                        tp_cum = prev_tp_grid.copy()
                        step_prec = np.zeros_like(t2m_c)

                    if "swrad" in fields:
                        sw_arr, sw_u = fields["swrad"]
                        if "J" in sw_u or float(np.nanmax(sw_arr)) > 5000.0:
                            dt_sec = max(1, (step - prev_step) * 3600)
                            swrad = np.maximum(0.0, (sw_arr - prev_sw_grid) / dt_sec)
                            prev_sw_grid = sw_arr
                        else:
                            swrad = np.maximum(0.0, sw_arr)
                    else:
                        swrad = np.full_like(t2m_c, np.nan)

                prev_tp_grid = tp_cum
                prev_step = step
                if step in MAP_STEPS:
                    tp_cum_cache[step] = tp_cum.copy()

                # İstasyonları örnekle
                series_by_var["t2m"][step_idx] = sampler.sample(t2m_c)
                series_by_var["td2m"][step_idx] = sampler.sample(td2m_c)
                series_by_var["rh2m"][step_idx] = sampler.sample(rh2m)
                series_by_var["mslp"][step_idx] = sampler.sample(mslp_hpa)
                series_by_var["precip"][step_idx] = sampler.sample(step_prec)
                series_by_var["w10"][step_idx] = sampler.sample(w10_kmh)
                series_by_var["wdir10"][step_idx] = sampler.sample(wdir10)
                series_by_var["swrad"][step_idx] = sampler.sample(swrad)
                if "gust10" in fields:
                    series_by_var["gust10"][step_idx] = sampler.sample(fields["gust10"][0] * 3.6)
                if "tcc" in fields:
                    tcc_arr, _ = fields["tcc"]
                    tcc_pct = tcc_arr * 100.0 if float(np.nanmax(tcc_arr)) <= 1.05 else tcc_arr
                    series_by_var["tcc"][step_idx] = sampler.sample(np.clip(tcc_pct, 0.0, 100.0))

                for lv in PL_LEVELS:
                    if f"t{lv}" in fields:
                        series_by_var[f"t{lv}"][step_idx] = sampler.sample(_to_celsius(fields[f"t{lv}"][0]))
                    if f"gh{lv}" in fields:
                        gh_arr, gh_u = fields[f"gh{lv}"]
                        if "s**-2" in gh_u or float(np.nanmedian(gh_arr)) > 15000.0:
                            gh_arr = gh_arr / 9.80665
                        series_by_var[f"gh{lv}"][step_idx] = sampler.sample(gh_arr)
                for lv in (850, 700):
                    if f"rh{lv}" in fields:
                        series_by_var[f"rh{lv}"][step_idx] = sampler.sample(np.clip(fields[f"rh{lv}"][0], 0.0, 100.0))

                # Harita çizimi
                if step in MAP_STEPS:
                    t850_c = _to_celsius(fields["t850"][0])
                    gh500_m = None
                    if "gh500" in fields:
                        gh_arr, gh_u = fields["gh500"]
                        gh500_m = gh_arr / 9.80665 if ("s**-2" in gh_u or float(np.nanmedian(gh_arr)) > 15000.0) else gh_arr

                    precip_24h = None
                    if step >= 24 and (step - 24) in tp_cum_cache:
                        precip_24h = np.maximum(0.0, tp_cum_cache[step] - tp_cum_cache[step - 24])

                    for dom_name, reg in regridders.items():
                        prefix = f"v1/maps/gem_015/{run_id}/{dom_name}"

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

                    for old_k in [k for k in tp_cum_cache if k < step - 24]:
                        del tp_cum_cache[old_k]

            print(f"[GEM 0.15°] Adim +{STATION_STEPS[batch_indices[-1]]:03d}h tamamlandi.", flush=True)

        print(f"[GEM 0.15°] {len(map_upload_queue)} harita dosyasi R2'ye yukleniyor...", flush=True)
        upload_files_parallel(map_upload_queue, max_workers=12)

        print("[GEM 0.15°] TR ilceleri + EU sehirleri R2'ye yukleniyor...", flush=True)
        station_meta = upload_station_outputs(
            model="gem_015",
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
        "model": "gem_015",
        "label": "ECCC GEM GDPS 0.15° (~15 km)",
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
        "pathTemplate": f"v1/maps/gem_015/{run_id}/{{domain}}/{{layer}}_f{{step3}}.{{ext}}",
        "stations": {**station_meta, "stepsHours": STATION_STEPS},
        "attribution": "ECCC MSC Open Data & GeoNames (CC BY 4.0)",
    }
    upload_json("v1/manifests/gem_015.json", manifest, max_age=300)
    print(f"[GEM 0.15°] TAMAMLANDI! ({station_meta['stationCount']} nokta, {station_meta['groupCount']} grup)", flush=True)


if __name__ == "__main__":
    main()
