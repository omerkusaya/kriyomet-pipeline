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
    build_manifest_layers,
    compute_snow_level_m,
    compute_snow_step_cm,
    render_step_maps,
)
from core.stations import (
    STATION_VAR_NAMES,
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

STATION_STEPS = list(range(0, 85, 1)) + list(range(87, 241, 3))
MAP_STEPS = set(range(0, 49, 3)) | set(range(54, 121, 6)) | set(range(132, 241, 12))

CORE_PL_LEVELS = (925, 850, 700, 500)
ALL_PL_LEVELS = (925, 850, 700, 500, 300)
_THREAD_LOCAL = threading.local()

VAR_PATTERNS = {
    "t2m": [r"^AirTemp_AGL-2m$", r"^TMP_TGL_2$"],
    "td2m": [r"^DewPoint_AGL-2m$", r"^DewPointTemp_AGL-2m$", r"^DewPoint.*_AGL-2m$", r"^DPT_TGL_2$"],
    "rh2m": [r"^RelHum_AGL-2m$", r"^RH_TGL_2$"],
    "mslp": [r"^Pressure_MSL$", r"^Pres_MSL$", r"^Pres.*_MSL$", r"^SeaLevel.*$", r"^PRMSL_MSL_0$"],
    "u10": [r"^WindU_AGL-10m$", r"^UGRD_TGL_10$"],
    "v10": [r"^WindV_AGL-10m$", r"^VGRD_TGL_10$"],
    "w10": [r"^WindSpeed_AGL-10m$", r"^WIND_TGL_10$"],
    "wdir10": [r"^WindDir_AGL-10m$", r"^WDIR_TGL_10$"],
    "gust10": [
        r"^WindGust_AGL-10m$",
        r"^WindGust_Sfc$",
        r"^GUST_TGL_10$",
        r"^GUST_SFC_0$",
        r"^(?!.*Min).*WindGust_.*$",
        r"^WindGust-Max_AGL-10m$",
        r"^WindGust-Max_Sfc$",
        r"^.*Gust.*_AGL-10m$",
        r"^.*Gust.*_Sfc$",
        r"^GUST_.*$",
    ],
    "precip": [
        r"^Precip-Accum_Sfc$",
        r"^TotalPrecip_Sfc$",
        r"^Total[-_]?Precip_Sfc$",
        r"^APCP_SFC_0$",
        r"^(?!.*(?:Conv|3h|6h|12h|24h)).*Precip[-_]?Accum.*_Sfc$",
        r"^(?!.*Conv).*Total[-_]?Precip.*_Sfc$",
        r"^(?!.*Conv).*Precip[-_]?Accum.*_Sfc$",
        r"^(?!.*Conv).*Precip.*_Sfc$",
    ],
    "tcc": [
        r"^TotalCloudCover_Sfc$",
        r"^TotalCloudCover_EAtm$",
        r"^TotalCloudCover.*$",
        r"^CloudCover.*_Sfc$",
        r"^TCDC_SFC_0$",
    ],
    "swrad": [r"^DownwardShortWave.*$", r"^Solar.*_Sfc$", r"^DSWRF_SFC_0$"],
    "cape": [r"^CAPE_Sfc$", r"^CAPE.*_Sfc$", r"^Conv.*Energy.*$", r"^CAPE_.*$"],
    "orog": [r"^GeopotentialHeight_Sfc$", r"^SurfaceGeo.*$", r"^HGT_SFC_0$"],
}
for _lv in ALL_PL_LEVELS:
    _l4 = f"{_lv:04d}"
    VAR_PATTERNS[f"t{_lv}"] = [rf"^AirTemp_IsbL-{_l4}$", rf"^TMP_ISBL_{_lv}$"]
    VAR_PATTERNS[f"gh{_lv}"] = [rf"^GeopotentialHeight_IsbL-{_l4}$", rf"^HGT_ISBL_{_lv}$"]
    VAR_PATTERNS[f"rh{_lv}"] = [rf"^RelHum_IsbL-{_l4}$", rf"^RH_ISBL_{_lv}$"]
    VAR_PATTERNS[f"u{_lv}"] = [rf"^WindU_IsbL-{_l4}$", rf"^UGRD_ISBL_{_lv}$"]
    VAR_PATTERNS[f"v{_lv}"] = [rf"^WindV_IsbL-{_l4}$", rf"^VGRD_ISBL_{_lv}$"]
    VAR_PATTERNS[f"w{_lv}"] = [rf"^WindSpeed_IsbL-{_l4}$", rf"^WIND_ISBL_{_lv}$"]
    VAR_PATTERNS[f"wd{_lv}"] = [rf"^WindDir_IsbL-{_l4}$", rf"^WDIR_ISBL_{_lv}$"]

EXTRA_3H_KEYS = (
    {"cape", "t300", "gh300", "rh925", "rh500", "rh300"}
    | {f"{p}{lv}" for lv in ALL_PL_LEVELS for p in ("u", "v", "w", "wd")}
)


def _get_session() -> requests.Session:
    if not hasattr(_THREAD_LOCAL, "session"):
        s = requests.Session()
        s.headers.update({"User-Agent": "Kriyomet-Pipeline/2.5 (ECCC MSC Open Data)"})
        _THREAD_LOCAL.session = s
    return _THREAD_LOCAL.session


def _http_get(url: str, timeout: int = 45, max_attempts: int = 4) -> bytes | None:
    sess = _get_session()
    for attempt in range(max_attempts):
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
            if attempt + 1 < max_attempts:
                time.sleep(2 ** attempt)
    return None


def _list_grib_files(dir_url: str) -> list[str]:
    raw = _http_get(dir_url, timeout=20, max_attempts=2)
    if not raw:
        return []
    return re.findall(r'href="([^"]+\.grib2)"', raw.decode("utf-8", errors="ignore"))


def detect_latest_completed_run() -> tuple[datetime, str, dict[str, str]]:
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
            print(f"[GEM 0.15°] Aday {ymd} {hh}Z atlandi (240/ dosya sayisi: {len(files_240)})", flush=True)
            continue

        sample_files = _list_grib_files(f"{base_dir}/006/") + _list_grib_files(f"{base_dir}/000/")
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

        for lv in ALL_PL_LEVELS:
            if f"u{lv}" in discovered and f"v{lv}" in discovered:
                discovered.pop(f"w{lv}", None)
                discovered.pop(f"wd{lv}", None)

        if {"t2m", "mslp", "t850"}.issubset(discovered.keys()):
            print(
                f"[GEM 0.15°] Run: {run_dt.strftime('%Y-%m-%d %H:%M UTC')} | Alanlar ({len(discovered)}): {sorted(discovered.keys())}",
                flush=True,
            )
            for dbg_k in ("mslp", "precip", "gust10"):
                print(f"[GEM 0.15°]   {dbg_k} -> {discovered.get(dbg_k, 'YOK')}", flush=True)
            rel_tokens = sorted(
                t for t in token_to_template
                if any(w in t.lower() for w in ("precip", "gust", "pres", "msl"))
            )
            print(f"[GEM 0.15°]   Mevcut Pres/Precip/Gust tokenleri: {rel_tokens}", flush=True)
            return run_dt, base_dir, discovered

        missing = {"t2m", "mslp", "t850"} - set(discovered.keys())
        print(
            f"[GEM 0.15°] Aday {ymd} {hh}Z eksik temel alanlar: {sorted(missing)} | Ornek tokenler: {sorted(token_to_template.keys())[:25]}",
            flush=True,
        )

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
    is_3h = (step % 3 == 0)
    keys_for_step = [
        k for k in templates
        if not (k == "orog" and step != 0)
        and not (k in ("precip", "swrad") and step == 0)
        and (is_3h or k not in EXTRA_3H_KEYS)
    ]

    def _get_one(k: str):
        fname = templates[k].format(step3=step3)
        return k, _http_get(f"{base_dir}/{step3}/{fname}")

    raw_results: list[tuple[str, bytes | None]] = []
    with ThreadPoolExecutor(max_workers=10) as pool:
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


def _to_meters(arr: np.ndarray, units: str = "") -> np.ndarray:
    return arr / 9.80665 if ("s**-2" in units or float(np.nanmedian(arr)) > 15000.0) else arr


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
    print(f"[GEM 0.15°] Katalog: {n_st} konum | {n_steps} istasyon adimi | {len(MAP_STEPS)} harita adimi", flush=True)

    series_by_var = {v: np.full((n_steps, n_st), np.nan, dtype=np.float32) for v in STATION_VAR_NAMES}
    model_elev_m = np.full(n_st, np.nan, dtype=np.float32)

    regridders = None
    sampler = None
    orog_grid = None
    tp_cum_cache: dict[int, np.ndarray] = {}
    snow_cum_cache: dict[int, np.ndarray] = {}
    prev_tp_grid = None
    snow_cum = None
    prev_sw_grid = None
    prev_sw_step = 0
    prev_prec_step = 0
    rendered_layers: set[str] = set()
    map_upload_queue: list[tuple[str, str, str, int]] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        batch_size = 3
        for start in range(0, n_steps, batch_size):
            batch_indices = list(range(start, min(start + batch_size, n_steps)))
            with ThreadPoolExecutor(max_workers=batch_size) as pool:
                futs = [pool.submit(fetch_step, base_dir, templates, STATION_STEPS[i]) for i in batch_indices]
                results = [f.result() for f in futs]

            for step_idx, (step, crop_cache, fields) in zip(batch_indices, results):
                if not fields:
                    continue

                if regridders is None and "lats" in crop_cache:
                    lats, lons = crop_cache["lats"], crop_cache["lons"]
                    regridders = {
                        name: RegularLatLonRegridder(lats, lons, cfg["bbox"], cfg["width"], cfg["height"])
                        for name, cfg in DOMAINS.items()
                    }
                    sampler = RegularGridStationSampler(lats, lons, stations)
                    prev_tp_grid = np.zeros((len(lats), len(lons)), dtype=np.float32)
                    snow_cum = np.zeros((len(lats), len(lons)), dtype=np.float32)
                    prev_sw_grid = np.zeros((len(lats), len(lons)), dtype=np.float32)
                    print(f"[GEM 0.15°] Kirpilmis izgaralar hazir: {len(lats)}x{len(lons)}", flush=True)

                if step == 0 and "orog" in fields:
                    orog_arr, orog_u = fields["orog"]
                    orog_grid = _to_meters(orog_arr, orog_u).astype(np.float32)
                    model_elev_m = sampler.sample(orog_grid).astype(np.float32)

                t2m_c = _to_celsius(fields["t2m"][0]) if "t2m" in fields else None
                mslp_hpa = None
                if "mslp" in fields:
                    mslp_raw = fields["mslp"][0]
                    mslp_hpa = mslp_raw / 100.0 if float(np.nanmedian(mslp_raw)) > 5000.0 else mslp_raw

                td2m_c = rh2m = None
                if t2m_c is not None:
                    if "td2m" in fields and "rh2m" in fields:
                        td2m_c = _to_celsius(fields["td2m"][0])
                        rh2m = np.clip(fields["rh2m"][0], 0.0, 100.0)
                    elif "td2m" in fields:
                        td2m_c = _to_celsius(fields["td2m"][0])
                        rh2m = _compute_rh(t2m_c, td2m_c)
                    elif "rh2m" in fields:
                        rh2m = np.clip(fields["rh2m"][0], 0.0, 100.0)
                        td2m_c = _compute_td(t2m_c, rh2m)

                w10_kmh = None
                if "u10" in fields and "v10" in fields:
                    u10, v10 = fields["u10"][0], fields["v10"][0]
                    w10_kmh = np.hypot(u10, v10) * 3.6
                    series_by_var["w10"][step_idx] = sampler.sample(w10_kmh)
                    series_by_var["wdir10"][step_idx] = sampler.sample((np.rad2deg(np.arctan2(-u10, -v10)) + 360.0) % 360.0)
                elif "w10" in fields:
                    w10_kmh = fields["w10"][0] * 3.6
                    series_by_var["w10"][step_idx] = sampler.sample(w10_kmh)
                    if "wdir10" in fields:
                        series_by_var["wdir10"][step_idx] = sampler.sample(fields["wdir10"][0])

                tcc_pct = None
                if "tcc" in fields:
                    tcc_arr, _ = fields["tcc"]
                    tcc_pct = np.clip(tcc_arr * 100.0 if float(np.nanmax(tcc_arr)) <= 1.05 else tcc_arr, 0.0, 100.0)
                cape_val = np.maximum(0.0, fields["cape"][0]) if "cape" in fields else None

                t_lv = {lv: _to_celsius(fields[f"t{lv}"][0]) for lv in ALL_PL_LEVELS if f"t{lv}" in fields}
                gh_lv = {lv: _to_meters(fields[f"gh{lv}"][0], fields[f"gh{lv}"][1]) for lv in ALL_PL_LEVELS if f"gh{lv}" in fields}
                rh_lv = {lv: np.clip(fields[f"rh{lv}"][0], 0.0, 100.0) for lv in ALL_PL_LEVELS if f"rh{lv}" in fields}
                w_lv: dict[int, np.ndarray] = {}
                wd_lv: dict[int, np.ndarray] = {}
                for lv in ALL_PL_LEVELS:
                    if f"u{lv}" in fields and f"v{lv}" in fields:
                        u_l, v_l = fields[f"u{lv}"][0], fields[f"v{lv}"][0]
                        w_lv[lv] = np.hypot(u_l, v_l) * 3.6
                        wd_lv[lv] = (np.rad2deg(np.arctan2(-u_l, -v_l)) + 360.0) % 360.0
                    elif f"w{lv}" in fields:
                        w_lv[lv] = fields[f"w{lv}"][0] * 3.6
                        if f"wd{lv}" in fields:
                            wd_lv[lv] = fields[f"wd{lv}"][0]

                if step == 0:
                    tp_cum = np.zeros_like(prev_tp_grid)
                    precip_rate = np.zeros_like(prev_tp_grid)
                    prev_prec_step = 0
                    series_by_var["precip"][step_idx] = 0.0
                    series_by_var["swrad"][step_idx] = 0.0
                else:
                    if "precip" in fields:
                        p_arr, p_u = fields["precip"]
                        tp_cum = p_arr * 1000.0 if p_u == "m" else p_arr
                        dt_prec_h = max(1, step - prev_prec_step)
                        step_prec = np.maximum(0.0, tp_cum - prev_tp_grid)
                        precip_rate = (step_prec / float(dt_prec_h)).astype(np.float32)
                        prev_tp_grid = tp_cum
                        prev_prec_step = step
                        series_by_var["precip"][step_idx] = sampler.sample(step_prec)
                        if t2m_c is not None:
                            snow_cum = snow_cum + compute_snow_step_cm(
                                step_prec, t2m_c, rh2m, w10_kmh,
                                [t_lv.get(925), t_lv.get(850), t_lv.get(700), t_lv.get(500)],
                            )
                    else:
                        tp_cum = prev_tp_grid
                        precip_rate = None

                    if "swrad" in fields:
                        sw_arr, sw_u = fields["swrad"]
                        if "J" in sw_u or float(np.nanmax(sw_arr)) > 5000.0:
                            dt_sec = max(1, (step - prev_sw_step) * 3600)
                            swrad = np.maximum(0.0, (sw_arr - prev_sw_grid) / dt_sec)
                            prev_sw_grid = sw_arr
                            prev_sw_step = step
                        else:
                            swrad = np.maximum(0.0, sw_arr)
                        series_by_var["swrad"][step_idx] = sampler.sample(swrad)

                if step in MAP_STEPS:
                    tp_cum_cache[step] = tp_cum.copy()
                    snow_cum_cache[step] = snow_cum.copy()

                if t2m_c is not None:
                    series_by_var["t2m"][step_idx] = sampler.sample(t2m_c)
                if td2m_c is not None:
                    series_by_var["td2m"][step_idx] = sampler.sample(td2m_c)
                if rh2m is not None:
                    series_by_var["rh2m"][step_idx] = sampler.sample(rh2m)
                if mslp_hpa is not None:
                    series_by_var["mslp"][step_idx] = sampler.sample(mslp_hpa)
                if "gust10" in fields:
                    g_arr, g_u = fields["gust10"]
                    g_u_l = g_u.lower()
                    if "km" in g_u_l:
                        gust_kmh = g_arr
                    elif "kt" in g_u_l or "knot" in g_u_l:
                        gust_kmh = g_arr * 1.852
                    else:
                        gust_kmh = g_arr * 3.6
                    series_by_var["gust10"][step_idx] = sampler.sample(gust_kmh)
                if tcc_pct is not None:
                    series_by_var["tcc"][step_idx] = sampler.sample(tcc_pct)
                if cape_val is not None:
                    series_by_var["cape"][step_idx] = sampler.sample(cape_val)

                for lv in ALL_PL_LEVELS:
                    if lv in t_lv:
                        series_by_var[f"t{lv}"][step_idx] = sampler.sample(t_lv[lv])
                    if lv in gh_lv:
                        series_by_var[f"gh{lv}"][step_idx] = sampler.sample(gh_lv[lv])
                    if lv in rh_lv:
                        series_by_var[f"rh{lv}"][step_idx] = sampler.sample(rh_lv[lv])
                    if lv in w_lv:
                        series_by_var[f"w{lv}"][step_idx] = sampler.sample(w_lv[lv])
                    if lv in wd_lv:
                        series_by_var[f"wd{lv}"][step_idx] = sampler.sample(wd_lv[lv])

                if step in MAP_STEPS:
                    precip_24h = np.maximum(0.0, tp_cum_cache[step] - tp_cum_cache[step - 24]) if (step >= 24 and (step - 24) in tp_cum_cache) else None
                    snow_24h = np.maximum(0.0, snow_cum_cache[step] - snow_cum_cache[step - 24]) if (step >= 24 and (step - 24) in snow_cum_cache) else None
                    snow_lvl = (
                        compute_snow_level_m(
                            t2m_c, rh2m, orog_grid,
                            [(gh_lv.get(925), t_lv.get(925)), (gh_lv.get(850), t_lv.get(850)), (gh_lv.get(700), t_lv.get(700)), (gh_lv.get(500), t_lv.get(500))],
                        )
                        if t2m_c is not None else None
                    )
                    render_step_maps(
                        "gem_015", run_id, step, regridders,
                        {
                            "t925": t_lv.get(925),
                            "t850": t_lv.get(850),
                            "t500": t_lv.get(500),
                            "z500_fill": gh_lv[500] / 10.0 if 500 in gh_lv else None,
                            "t2m": t2m_c,
                            "rh2m": rh2m,
                            "wind10m": w10_kmh,
                            "jet300": w_lv.get(300),
                            "cape": cape_val,
                            "tcc": tcc_pct,
                            "rh850": rh_lv.get(850),
                            "snow_level": snow_lvl,
                            "precip_rate": precip_rate,
                            "precip_24h": precip_24h,
                            "snow_24h": snow_24h,
                            "mslp": mslp_hpa,
                            "z500_dam": gh_lv[500] / 10.0 if 500 in gh_lv else None,
                        },
                        tmpdir, map_upload_queue, rendered_layers,
                    )
                    for old_k in [k for k in tp_cum_cache if k < step - 24]:
                        del tp_cum_cache[old_k]
                        snow_cum_cache.pop(old_k, None)

                if step % 12 == 0:
                    print(f"[GEM 0.15°] +{step:03d}h tamamlandi.", flush=True)

        print(f"[GEM 0.15°] {len(map_upload_queue)} harita dosyasi R2'ye yukleniyor...", flush=True)
        upload_files_parallel(map_upload_queue, max_workers=12)

        print("[GEM 0.15°] TR ilceleri + EU sehirleri + run arsivi R2'ye yukleniyor...", flush=True)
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
        "schemaVersion": "1.1",
        "model": "gem_015",
        "label": "ECCC GEM GDPS 0.15° (~15 km)",
        "runIso": run_iso,
        "runId": run_id,
        "maxStepHours": 240,
        "updatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "domains": {
            k: {"bbox": v["bbox"], "crs": "EPSG:3857", "width": v["width"], "height": v["height"]}
            for k, v in DOMAINS.items()
        },
        "stepsHours": sorted_map_steps,
        "layers": build_manifest_layers(sorted_map_steps, rendered_layers),
        "pathTemplate": f"v1/maps/gem_015/{run_id}/{{domain}}/{{layer}}_f{{step3}}.{{ext}}",
        "stations": {**station_meta, "stepsHours": STATION_STEPS},
        "attribution": "ECCC MSC Open Data & GeoNames (CC BY 4.0)",
    }
    upload_json("v1/manifests/gem_015.json", manifest, max_age=300)
    print(f"[GEM 0.15°] TAMAMLANDI! (+240h, {len(rendered_layers)} katman, {station_meta['stationCount']} nokta)", flush=True)


if __name__ == "__main__":
    main()
