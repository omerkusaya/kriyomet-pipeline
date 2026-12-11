import os
import tempfile
import time
from datetime import datetime, timedelta, timezone

import eccodes
import numpy as np
import requests
from scipy.interpolate import RegularGridInterpolator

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

BASE_URLS = [
    "https://meteofrance-pnt.s3.rbx.io.cloud.ovh.net/pnt",
    "https://object.data.gouv.fr/meteofrance-pnt/pnt",
]

DOMAINS = {
    "tr": {"bbox": [25.0, 35.0, 46.0, 43.0], "width": 1050, "height": 520},
    "eu": {"bbox": [-12.0, 32.0, 48.0, 66.0], "width": 1200, "height": 960},
}

TARGET_LATS = np.round(np.arange(30.0, 68.01, 0.1), 2)
TARGET_LONS = np.round(np.arange(-14.0, 50.01, 0.1), 2)
WEST_MASK = TARGET_LONS <= 42.0
EAST_MASK = ~WEST_MASK

ALL_MAP_STEPS = set(range(0, 49, 3)) | set(range(54, 103, 6))
CORE_PL_LEVELS = (925, 850, 700, 500)
ALL_PL_LEVELS = (925, 850, 700, 500, 300)

ALL_WINDOWS_01 = [
    (12, "000H012H"), (24, "013H024H"), (36, "025H036H"), (48, "037H048H"),
    (60, "049H060H"), (72, "061H072H"), (84, "073H084H"), (96, "085H096H"),
    (102, "097H102H"),
]
ALL_WINDOWS_025 = [
    (24, "000H024H"), (48, "025H048H"), (72, "049H072H"), (102, "073H102H"),
]

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Kriyomet-Pipeline/2.5 (Meteo-France Open Data)"})


def _pkg_url(base: str, run_iso: str, res_code: str, pkg: str, win: str) -> str:
    return f"{base}/{run_iso}/arpege/{res_code}/{pkg}/arpege__{res_code}__{pkg}__{win}__{run_iso}.grib2"


def detect_latest_completed_run() -> tuple[str, datetime, str, int]:
    now = datetime.now(timezone.utc)
    base_hour = (now.hour // 6) * 6
    latest_candidate = now.replace(hour=base_hour, minute=0, second=0, microsecond=0)
    candidates = [latest_candidate - timedelta(hours=6 * i) for i in range(8)]

    probes = [
        (102, "097H102H", "073H102H"),
        (72, "061H072H", "049H072H"),
        (60, "049H060H", "049H072H"),
    ]

    for base in BASE_URLS:
        for run_dt in candidates:
            run_iso = run_dt.strftime("%Y-%m-%dT%H:00:00Z")
            for max_h, w01, w25 in probes:
                check_urls = [
                    _pkg_url(base, run_iso, "01", "SP1", w01),
                    _pkg_url(base, run_iso, "01", "IP1", w01),
                    _pkg_url(base, run_iso, "025", "SP1", w25),
                    _pkg_url(base, run_iso, "025", "IP1", w25),
                    _pkg_url(base, run_iso, "025", "SP2", w25),
                ]
                try:
                    ok = all(
                        SESSION.head(u, timeout=15, allow_redirects=True).status_code == 200
                        for u in check_urls
                    )
                    if ok:
                        run_id = run_dt.strftime("%Y%m%d_%Hz")
                        print(f"[ARPEGE] Run: {run_iso} ({run_id}) | Vade: +{max_h}h", flush=True)
                        return base, run_dt, run_iso, max_h
                except requests.RequestException:
                    continue
    raise RuntimeError("ARPEGE tamamlanmis run bulunamadi.")


def _download_file(url: str, dest_path: str, optional: bool = False) -> bool:
    for attempt in range(4):
        try:
            with SESSION.get(url, stream=True, timeout=120, allow_redirects=True) as r:
                if optional and r.status_code == 404:
                    print(f"[ARPEGE] Uyari (404, atlandi): {url}", flush=True)
                    return False
                r.raise_for_status()
                with open(dest_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
            return True
        except requests.RequestException:
            if attempt == 3:
                if optional:
                    print(f"[ARPEGE] Uyari (indirme atlandi): {url}", flush=True)
                    return False
                raise
            time.sleep(2 ** attempt)
    return False


def _classify_message(gid, want_steps: set[int]) -> tuple[str | None, int]:
    end_step = int(eccodes.codes_get(gid, "endStep"))
    if end_step not in want_steps:
        return None, end_step

    short = eccodes.codes_get(gid, "shortName")
    levtype = eccodes.codes_get(gid, "typeOfLevel")
    level = int(eccodes.codes_get(gid, "level"))
    is_3h = (end_step % 3 == 0)

    if levtype == "heightAboveGround":
        if level == 2:
            if short in ("2t", "t"):
                return "t2m", end_step
            if short in ("2d", "d2m"):
                return "td2m", end_step
            if short in ("2r", "r"):
                return "rh2m", end_step
        elif level == 10:
            if short in ("10u", "u"):
                return "u10", end_step
            if short in ("10v", "v"):
                return "v10", end_step
            if short in ("10efg", "efg10", "ugust", "10ugust"):
                return "ugust10", end_step
            if short in ("10nfg", "nfg10", "vgust", "10vgust"):
                return "vgust10", end_step
            if short in ("10fg", "fg10", "i10fg", "gust", "10fg3", "fg310"):
                return "gust10", end_step
            try:
                pcat = int(eccodes.codes_get(gid, "parameterCategory"))
                pnum = int(eccodes.codes_get(gid, "parameterNumber"))
                if pcat == 2:
                    if pnum == 23:
                        return "ugust10", end_step
                    if pnum == 24:
                        return "vgust10", end_step
                    if pnum == 22:
                        return "gust10", end_step
            except Exception:
                pass
    elif levtype == "meanSea" and short in ("prmsl", "msl"):
        return "mslp", end_step
    elif levtype in ("surface", "entireAtmosphere", "mostUnstableParcel", "atmosphereSingleLayer"):
        if short == "tp":
            return "precip", end_step
        if short in ("rain", "lsrr", "crr"):
            return "rain", end_step
        if short in ("snow", "lssfr", "csf"):
            return "snow", end_step
        if short in ("10fg", "fg10", "i10fg", "gust"):
            return "gust10", end_step
        if short in ("tcc", "tcdc"):
            return "tcc", end_step
        if short in ("ssrd", "dswrf"):
            return "swrad", end_step
        if short in ("cape", "mucape") and is_3h:
            return "cape", end_step
        if short in ("z", "orog") and end_step == 0:
            return "orog", end_step
    elif levtype == "isobaricInhPa" and level in ALL_PL_LEVELS:
        if short == "t" and (level in CORE_PL_LEVELS or is_3h):
            return f"t{level}", end_step
        if short in ("gh", "z") and (level in CORE_PL_LEVELS or is_3h):
            return f"gh{level}", end_step
        if short == "r" and (level in (850, 700) or is_3h):
            return f"rh{level}", end_step
        if short == "u" and is_3h:
            return f"u{level}", end_step
        if short == "v" and is_3h:
            return f"v{level}", end_step

    return None, end_step


def _extract_package(
    grib_path: str,
    target_lons_sub: np.ndarray,
    want_steps: set[int],
    store: dict[tuple[str, int], np.ndarray],
) -> None:
    pts = None
    flip_lat = False
    lon_order = None
    grid_meta = None

    with open(grib_path, "rb") as f:
        while True:
            gid = eccodes.codes_grib_new_from_file(f)
            if gid is None:
                break
            try:
                tag, step = _classify_message(gid, want_steps)
                if tag is None:
                    continue

                ni = int(eccodes.codes_get(gid, "Ni"))
                nj = int(eccodes.codes_get(gid, "Nj"))
                vals = eccodes.codes_get_values(gid).astype(np.float32)
                if eccodes.codes_get(gid, "bitmapPresent") == 1:
                    missing = eccodes.codes_get(gid, "missingValue")
                    vals[vals == missing] = np.nan
                arr = vals.reshape(nj, ni)

                if pts is None:
                    lat1 = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
                    lat2 = float(eccodes.codes_get(gid, "latitudeOfLastGridPointInDegrees"))
                    lon1 = float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
                    di = float(eccodes.codes_get(gid, "iDirectionIncrementInDegrees"))

                    lats_raw = np.linspace(lat1, lat2, nj, dtype=np.float64)
                    flip_lat = lats_raw[0] > lats_raw[-1]
                    lats_asc = lats_raw[::-1] if flip_lat else lats_raw

                    lons_raw = (lon1 + np.arange(ni, dtype=np.float64) * di) % 360.0
                    lons_180 = np.where(lons_raw > 180.0, lons_raw - 360.0, lons_raw)
                    lon_order = np.argsort(lons_180)
                    lons_asc = lons_180[lon_order]

                    lon2d, lat2d = np.meshgrid(target_lons_sub, TARGET_LATS)
                    pts = np.column_stack((lat2d.ravel(), lon2d.ravel()))
                    grid_meta = (lats_asc, lons_asc, (len(TARGET_LATS), len(target_lons_sub)))

                if flip_lat:
                    arr = arr[::-1, :]
                arr = arr[:, lon_order]

                lats_asc, lons_asc, out_shape = grid_meta
                interp = RegularGridInterpolator(
                    (lats_asc, lons_asc), arr, method="linear", bounds_error=False, fill_value=np.nan
                )
                store[(tag, step)] = interp(pts).reshape(out_shape).astype(np.float32)
            finally:
                eccodes.codes_release(gid)


def _to_celsius(arr: np.ndarray) -> np.ndarray:
    return arr - 273.15 if float(np.nanmedian(arr)) > 150.0 else arr


def _to_meters(arr: np.ndarray) -> np.ndarray:
    return arr / 9.80665 if float(np.nanmedian(arr)) > 15000.0 else arr


def _compute_rh(t_c: np.ndarray, td_c: np.ndarray) -> np.ndarray:
    rh = 100.0 * np.exp((17.625 * td_c) / (243.04 + td_c) - (17.625 * t_c) / (243.04 + t_c))
    return np.clip(rh, 0.0, 100.0).astype(np.float32)


def _compute_td(t_c: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    rh_safe = np.clip(rh_pct, 1.0, 100.0) / 100.0
    gamma = np.log(rh_safe) + (17.625 * t_c) / (243.04 + t_c)
    return ((243.04 * gamma) / (17.625 - gamma)).astype(np.float32)


def main():
    base, run_dt, run_iso, max_h = detect_latest_completed_run()
    run_id = run_dt.strftime("%Y%m%d_%Hz")

    station_steps = list(range(0, min(48, max_h) + 1, 1)) + list(range(51, max_h + 1, 3))
    want_steps = set(station_steps)
    map_steps = {h for h in ALL_MAP_STEPS if h <= max_h}

    windows_01 = [w for end_h, w in ALL_WINDOWS_01 if end_h <= max_h]
    windows_025 = [w for end_h, w in ALL_WINDOWS_025 if end_h <= max_h or (max_h == 60 and w == "049H072H")]

    stations = build_station_catalog()
    n_st = len(stations)
    n_steps = len(station_steps)
    print(f"[ARPEGE] Katalog: {n_st} konum | {n_steps} istasyon adimi | {len(map_steps)} harita adimi", flush=True)

    west_store: dict[tuple[str, int], np.ndarray] = {}
    east_store: dict[tuple[str, int], np.ndarray] = {}
    lons_west = TARGET_LONS[WEST_MASK]
    lons_east = TARGET_LONS[EAST_MASK]

    with tempfile.TemporaryDirectory() as tmpdir:
        for pkg, is_opt in (("SP1", False), ("IP1", False), ("SP2", True)):
            for win in windows_01:
                url = _pkg_url(base, run_iso, "01", pkg, win)
                local_grib = os.path.join(tmpdir, f"01_{pkg}_{win}.grib2")
                if _download_file(url, local_grib, optional=is_opt):
                    _extract_package(local_grib, lons_west, want_steps, west_store)
                    os.remove(local_grib)
            print(f"[ARPEGE 0.1°] {pkg} paketi islendi.", flush=True)

        for pkg, is_opt in (("SP1", False), ("IP1", False), ("SP2", True)):
            for win in windows_025:
                url = _pkg_url(base, run_iso, "025", pkg, win)
                local_grib = os.path.join(tmpdir, f"025_{pkg}_{win}.grib2")
                if _download_file(url, local_grib, optional=is_opt):
                    _extract_package(local_grib, lons_east, want_steps, east_store)
                    os.remove(local_grib)
            print(f"[ARPEGE 0.25°] Dogu yamasi {pkg} islendi.", flush=True)

        merged: dict[tuple[str, int], np.ndarray] = {}
        for key in set(west_store.keys()) | set(east_store.keys()):
            w_arr = west_store.get(key)
            e_arr = east_store.get(key)
            if w_arr is None:
                w_arr = np.full((len(TARGET_LATS), len(lons_west)), np.nan, dtype=np.float32)
            if e_arr is None:
                e_arr = np.full((len(TARGET_LATS), len(lons_east)), np.nan, dtype=np.float32)
            merged[key] = np.concatenate([w_arr, e_arr], axis=1)

        west_store.clear()
        east_store.clear()

        has_vec_gust = any(k[0] == "ugust10" for k in merged) and any(k[0] == "vgust10" for k in merged)
        has_scl_gust = any(k[0] == "gust10" for k in merged)
        print(f"[ARPEGE] Hamle durumu -> vektor(efg/nfg): {has_vec_gust} | skaler(gust): {has_scl_gust}", flush=True)

        regridders = {
            name: RegularLatLonRegridder(TARGET_LATS, TARGET_LONS, cfg["bbox"], cfg["width"], cfg["height"])
            for name, cfg in DOMAINS.items()
        }
        sampler = RegularGridStationSampler(TARGET_LATS, TARGET_LONS, stations)

        series_by_var = {v: np.full((n_steps, n_st), np.nan, dtype=np.float32) for v in STATION_VAR_NAMES}
        model_elev_m = np.full(n_st, np.nan, dtype=np.float32)

        orog_grid = None
        if ("orog", 0) in merged:
            orog_grid = _to_meters(merged[("orog", 0)]).astype(np.float32)
            model_elev_m = sampler.sample(orog_grid).astype(np.float32)

        shape_2d = (len(TARGET_LATS), len(TARGET_LONS))
        tp_cum_cache: dict[int, np.ndarray] = {}
        snow_cum_cache: dict[int, np.ndarray] = {}
        prev_tp = np.zeros(shape_2d, dtype=np.float32)
        snow_cum = np.zeros(shape_2d, dtype=np.float32)
        prev_ssrd = np.zeros(shape_2d, dtype=np.float32)
        prev_step = 0
        rendered_layers: set[str] = set()
        map_upload_queue: list[tuple[str, str, str, int]] = []

        for step_idx, step in enumerate(station_steps):
            t2m_c = _to_celsius(merged[("t2m", step)]) if ("t2m", step) in merged else None
            mslp_hpa = None
            if ("mslp", step) in merged:
                mslp_raw = merged[("mslp", step)]
                mslp_hpa = mslp_raw / 100.0 if float(np.nanmedian(mslp_raw)) > 5000.0 else mslp_raw

            td2m_c = rh2m = None
            if t2m_c is not None:
                if ("td2m", step) in merged and ("rh2m", step) in merged:
                    td2m_c = _to_celsius(merged[("td2m", step)])
                    rh2m = np.clip(merged[("rh2m", step)], 0.0, 100.0)
                elif ("td2m", step) in merged:
                    td2m_c = _to_celsius(merged[("td2m", step)])
                    rh2m = _compute_rh(t2m_c, td2m_c)
                elif ("rh2m", step) in merged:
                    rh2m = np.clip(merged[("rh2m", step)], 0.0, 100.0)
                    td2m_c = _compute_td(t2m_c, rh2m)

            w10_kmh = None
            if ("u10", step) in merged and ("v10", step) in merged:
                u10, v10 = merged[("u10", step)], merged[("v10", step)]
                w10_kmh = np.hypot(u10, v10) * 3.6
                wdir10 = (np.rad2deg(np.arctan2(-u10, -v10)) + 360.0) % 360.0
                series_by_var["w10"][step_idx] = sampler.sample(w10_kmh)
                series_by_var["wdir10"][step_idx] = sampler.sample(wdir10)

            tcc_pct = None
            if ("tcc", step) in merged:
                tcc_arr = merged[("tcc", step)]
                tcc_pct = np.clip(tcc_arr * 100.0 if float(np.nanmax(tcc_arr)) <= 1.05 else tcc_arr, 0.0, 100.0)
            cape_val = np.maximum(0.0, merged[("cape", step)]) if ("cape", step) in merged else None

            t_lv = {lv: _to_celsius(merged[(f"t{lv}", step)]) for lv in ALL_PL_LEVELS if (f"t{lv}", step) in merged}
            gh_lv = {lv: _to_meters(merged[(f"gh{lv}", step)]) for lv in ALL_PL_LEVELS if (f"gh{lv}", step) in merged}
            rh_lv = {lv: np.clip(merged[(f"rh{lv}", step)], 0.0, 100.0) for lv in ALL_PL_LEVELS if (f"rh{lv}", step) in merged}
            w_lv: dict[int, np.ndarray] = {}
            wd_lv: dict[int, np.ndarray] = {}
            for lv in ALL_PL_LEVELS:
                if (f"u{lv}", step) in merged and (f"v{lv}", step) in merged:
                    u_l, v_l = merged[(f"u{lv}", step)], merged[(f"v{lv}", step)]
                    w_lv[lv] = np.hypot(u_l, v_l) * 3.6
                    wd_lv[lv] = (np.rad2deg(np.arctan2(-u_l, -v_l)) + 360.0) % 360.0

            if step == 0:
                tp_cum = np.zeros(shape_2d, dtype=np.float32)
                step_prec = np.zeros(shape_2d, dtype=np.float32)
                precip_rate = np.zeros(shape_2d, dtype=np.float32)
                swrad = np.zeros(shape_2d, dtype=np.float32)
            else:
                if ("precip", step) in merged:
                    p_arr = merged[("precip", step)]
                elif ("rain", step) in merged or ("snow", step) in merged:
                    p_arr = merged.get(("rain", step), np.zeros(shape_2d, dtype=np.float32)) + merged.get(("snow", step), np.zeros(shape_2d, dtype=np.float32))
                else:
                    p_arr = prev_tp
                tp_cum = np.maximum(0.0, p_arr)
                step_prec = np.maximum(0.0, tp_cum - prev_tp)
                dt_h = max(1, step - prev_step)
                precip_rate = (step_prec / float(dt_h)).astype(np.float32)

                if t2m_c is not None:
                    snow_cum = snow_cum + compute_snow_step_cm(
                        step_prec, t2m_c, rh2m, w10_kmh, [t_lv.get(925), t_lv.get(850), t_lv.get(700), t_lv.get(500)]
                    )

                if ("swrad", step) in merged:
                    dt_sec = max(1, (step - prev_step) * 3600)
                    swrad = np.maximum(0.0, (merged[("swrad", step)] - prev_ssrd) / dt_sec)
                    prev_ssrd = merged[("swrad", step)]
                else:
                    swrad = None

            prev_tp = tp_cum
            prev_step = step
            if step in map_steps:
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
            series_by_var["precip"][step_idx] = sampler.sample(step_prec)
            if swrad is not None:
                series_by_var["swrad"][step_idx] = sampler.sample(swrad)
            if ("gust10", step) in merged:
                series_by_var["gust10"][step_idx] = sampler.sample(merged[("gust10", step)] * 3.6)
            elif ("ugust10", step) in merged and ("vgust10", step) in merged:
                gust10_kmh = np.hypot(merged[("ugust10", step)], merged[("vgust10", step)]) * 3.6
                series_by_var["gust10"][step_idx] = sampler.sample(gust10_kmh)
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
                    series_by_var[f"wd{lv}"][step_idx] = sampler.sample(wd_lv[lv])

            if step in map_steps:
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
                    "arpege", run_id, step, regridders,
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

        print(f"[ARPEGE] {len(map_upload_queue)} harita dosyasi R2'ye yukleniyor...", flush=True)
        upload_files_parallel(map_upload_queue, max_workers=12)

        print("[ARPEGE] TR ilceleri + EU sehirleri + run arsivi R2'ye yukleniyor...", flush=True)
        station_meta = upload_station_outputs(
            model="arpege",
            run_iso=run_iso,
            run_id=run_id,
            steps_hours=station_steps,
            stations=stations,
            series_by_var=series_by_var,
            model_elev_m=model_elev_m,
            tmpdir=tmpdir,
        )

    sorted_map_steps = sorted(map_steps)
    manifest = {
        "schemaVersion": "1.1",
        "model": "arpege",
        "label": "Météo-France ARPEGE 0.1° (~11 km)",
        "runIso": run_iso,
        "runId": run_id,
        "maxStepHours": max_h,
        "updatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "domains": {
            k: {"bbox": v["bbox"], "crs": "EPSG:3857", "width": v["width"], "height": v["height"]}
            for k, v in DOMAINS.items()
        },
        "stepsHours": sorted_map_steps,
        "layers": build_manifest_layers(sorted_map_steps, rendered_layers),
        "pathTemplate": f"v1/maps/arpege/{run_id}/{{domain}}/{{layer}}_f{{step3}}.{{ext}}",
        "stations": {**station_meta, "stepsHours": station_steps},
        "attribution": "Météo-France Open Data (Etalab 2.0) & GeoNames (CC BY 4.0)",
    }
    upload_json("v1/manifests/arpege.json", manifest, max_age=300)
    print(f"[ARPEGE] TAMAMLANDI! (+{max_h}h, {len(rendered_layers)} katman, {station_meta['stationCount']} nokta)", flush=True)


if __name__ == "__main__":
    main()
