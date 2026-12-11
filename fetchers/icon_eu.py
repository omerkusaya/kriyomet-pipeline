import os
import re
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import eccodes
import numpy as np
import requests

from core.r2 import upload_files_parallel, upload_json
from core.render import (
    IcosahedralRegridder,
    build_manifest_layers,
    compute_snow_level_m,
    compute_snow_step_cm,
    render_step_maps,
)
from core.stations import (
    STATION_VAR_NAMES,
    IcosahedralStationSampler,
    build_station_catalog,
    upload_station_outputs,
)

BASE_URL = "https://opendata.dwd.de/weather/nwp/v1/m/icon-eu"

DOMAINS = {
    "tr": {"bbox": [25.0, 35.0, 46.0, 43.0], "width": 1050, "height": 520},
    "eu": {"bbox": [-12.0, 32.0, 48.0, 66.0], "width": 1200, "height": 960},
}

STATION_STEPS = list(range(0, 79, 1)) + list(range(81, 121, 3))
MAP_STEPS = set(range(0, 49, 3)) | set(range(54, 121, 6))
CORE_PL_LEVELS = (925, 850, 700, 500)
ALL_PL_LEVELS = (925, 850, 700, 500, 300)

_THREAD_LOCAL = threading.local()


def _get_session() -> requests.Session:
    if not hasattr(_THREAD_LOCAL, "session"):
        s = requests.Session()
        s.headers.update({"User-Agent": "Kriyomet-Pipeline/2.5 (CC-BY-4.0 DWD Open Data)"})
        _THREAD_LOCAL.session = s
    return _THREAD_LOCAL.session


def _single_url(param: str, run_enc: str, hour: int) -> str:
    return f"{BASE_URL}/p/{param}/r/{run_enc}/s/PT{hour:03d}H00M.grib2"


def _pressure_url(param: str, hpa: int, run_enc: str, hour: int) -> str:
    return f"{BASE_URL}/p/{param}/lvt1/100/lv1/{hpa * 100}/r/{run_enc}/s/PT{hour:03d}H00M.grib2"


def detect_latest_completed_run() -> tuple[str, str]:
    sess = _get_session()
    resp = sess.get(f"{BASE_URL}/p/T_2M/r/", timeout=30)
    resp.raise_for_status()

    matches = re.findall(r'(\d{4}-\d{2}-\d{2}T(?:00|06|12|18)(?::|%3A)00)/', resp.text)
    unique_runs = sorted({m.replace("%3A", ":") for m in matches}, reverse=True)

    for run_iso in unique_runs:
        run_enc = run_iso.replace(":", "%3A")
        head = sess.head(_single_url("T_2M", run_enc, 120), timeout=15)
        if head.status_code == 200:
            run_id = run_iso.replace("-", "").replace("T", "_").replace(":00", "z")
            return run_iso, run_id

    raise RuntimeError("Tamamlanmis (+120h) ICON-EU run'i bulunamadi.")


def fetch_grib_values(url: str, optional: bool = False) -> np.ndarray | None:
    sess = _get_session()
    content = None
    for attempt in range(4):
        try:
            resp = sess.get(url, timeout=45)
            if resp.status_code == 200:
                content = resp.content
                break
            if optional and resp.status_code == 404:
                return None
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt)
                continue
            resp.raise_for_status()
        except requests.RequestException:
            if attempt == 3:
                if optional:
                    return None
                raise
            time.sleep(2 ** attempt)

    if content is None:
        if optional:
            return None
        raise RuntimeError(f"Indirme basarisiz: {url}")

    gid = eccodes.codes_new_from_message(content)
    try:
        vals = eccodes.codes_get_values(gid).astype(np.float32)
        if eccodes.codes_get(gid, "bitmapPresent") == 1:
            missing = eccodes.codes_get(gid, "missingValue")
            vals[vals == missing] = np.nan
        return vals
    finally:
        eccodes.codes_release(gid)


def fetch_step_bundle(run_enc: str, hour: int) -> tuple[int, dict[str, np.ndarray]]:
    tasks: dict[str, tuple[str, bool]] = {
        "t2m": (_single_url("T_2M", run_enc, hour), False),
        "td2m": (_single_url("TD_2M", run_enc, hour), True),
        "rh2m": (_single_url("RELHUM_2M", run_enc, hour), True),
        "mslp": (_single_url("PMSL", run_enc, hour), False),
        "u10": (_single_url("U_10M", run_enc, hour), False),
        "v10": (_single_url("V_10M", run_enc, hour), False),
        "tcc": (_single_url("CLCT", run_enc, hour), True),
    }
    if hour > 0:
        tasks["precip"] = (_single_url("TOT_PREC", run_enc, hour), False)
        tasks["gust10"] = (_single_url("VMAX_10M", run_enc, hour), True)
        tasks["swrad"] = (_single_url("ASOB_S", run_enc, hour), True)
    else:
        tasks["orog"] = (_single_url("HSURF", run_enc, 0), True)

    for lv in CORE_PL_LEVELS:
        tasks[f"t{lv}"] = (_pressure_url("T", lv, run_enc, hour), lv != 850)
        tasks[f"gh{lv}"] = (_pressure_url("FI", lv, run_enc, hour), True)
    for lv in (850, 700):
        tasks[f"rh{lv}"] = (_pressure_url("RELHUM", lv, run_enc, hour), True)

    if hour % 3 == 0:
        tasks["cape"] = (_single_url("CAPE_ML", run_enc, hour), True)
        tasks["t300"] = (_pressure_url("T", 300, run_enc, hour), True)
        tasks["gh300"] = (_pressure_url("FI", 300, run_enc, hour), True)
        for lv in (925, 500, 300):
            tasks[f"rh{lv}"] = (_pressure_url("RELHUM", lv, run_enc, hour), True)
        for lv in ALL_PL_LEVELS:
            tasks[f"u{lv}"] = (_pressure_url("U", lv, run_enc, hour), True)
            tasks[f"v{lv}"] = (_pressure_url("V", lv, run_enc, hour), True)

    out: dict[str, np.ndarray] = {}
    with ThreadPoolExecutor(max_workers=10) as pool:
        futs = {k: pool.submit(fetch_grib_values, url, opt) for k, (url, opt) in tasks.items()}
        for k, fut in futs.items():
            val = fut.result()
            if val is not None:
                out[k] = val
    return hour, out


def main():
    run_iso, run_id = detect_latest_completed_run()
    run_enc = run_iso.replace(":", "%3A")
    print(f"[ICON-EU] Secilen run: {run_iso}Z ({run_id})", flush=True)

    clat = fetch_grib_values(_single_url("CLAT", run_enc, 0))
    clon = fetch_grib_values(_single_url("CLON", run_enc, 0))
    if np.nanmax(np.abs(clat)) <= 4.0:
        clat = np.rad2deg(clat)
        clon = np.rad2deg(clon)

    regridders = {
        name: IcosahedralRegridder(clat, clon, cfg["bbox"], cfg["width"], cfg["height"])
        for name, cfg in DOMAINS.items()
    }
    stations = build_station_catalog()
    sampler = IcosahedralStationSampler(clat, clon, stations)
    n_st = len(stations)
    n_steps = len(STATION_STEPS)
    print(f"[ICON-EU] Grid: {clat.size:,} hucre | {n_st} konum | {n_steps} istasyon adimi | {len(MAP_STEPS)} harita adimi", flush=True)

    series_by_var = {v: np.full((n_steps, n_st), np.nan, dtype=np.float32) for v in STATION_VAR_NAMES}
    model_elev_m = np.full(n_st, np.nan, dtype=np.float32)

    orog_grid = None
    tp_cum_cache: dict[int, np.ndarray] = {}
    snow_cum_cache: dict[int, np.ndarray] = {}
    prev_tp = np.zeros_like(clat, dtype=np.float32)
    snow_cum = np.zeros_like(clat, dtype=np.float32)
    prev_asob = np.zeros_like(clat, dtype=np.float32)
    prev_step = 0
    rendered_layers: set[str] = set()
    map_upload_queue: list[tuple[str, str, str, int]] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        batch_size = 3
        for start in range(0, n_steps, batch_size):
            batch_indices = list(range(start, min(start + batch_size, n_steps)))
            with ThreadPoolExecutor(max_workers=batch_size) as pool:
                futs = [pool.submit(fetch_step_bundle, run_enc, STATION_STEPS[i]) for i in batch_indices]
                results = [f.result() for f in futs]

            for step_idx, (h, fields) in zip(batch_indices, results):
                if h == 0 and "orog" in fields:
                    orog_grid = fields["orog"].astype(np.float32)
                    model_elev_m = sampler.sample(orog_grid).astype(np.float32)

                t2m_c = fields["t2m"] - 273.15
                mslp_hpa = fields["mslp"] / 100.0
                u10, v10 = fields["u10"], fields["v10"]
                w10_kmh = np.hypot(u10, v10) * 3.6
                wdir10 = (np.rad2deg(np.arctan2(-u10, -v10)) + 360.0) % 360.0
                tcc_pct = np.clip(fields["tcc"], 0.0, 100.0) if "tcc" in fields else None
                cape_val = np.maximum(0.0, fields["cape"]) if "cape" in fields else None

                td2m_c = fields["td2m"] - 273.15 if "td2m" in fields else np.full_like(t2m_c, np.nan)
                if "rh2m" in fields:
                    rh2m = np.clip(fields["rh2m"], 0.0, 100.0)
                elif "td2m" in fields:
                    rh2m = np.clip(
                        100.0 * np.exp((17.625 * td2m_c) / (243.04 + td2m_c) - (17.625 * t2m_c) / (243.04 + t2m_c)),
                        0.0, 100.0,
                    )
                else:
                    rh2m = np.full_like(t2m_c, np.nan)

                t_lv = {lv: fields[f"t{lv}"] - 273.15 for lv in ALL_PL_LEVELS if f"t{lv}" in fields}
                gh_lv = {lv: fields[f"gh{lv}"] / 9.80665 for lv in ALL_PL_LEVELS if f"gh{lv}" in fields}
                rh_lv = {lv: np.clip(fields[f"rh{lv}"], 0.0, 100.0) for lv in ALL_PL_LEVELS if f"rh{lv}" in fields}
                w_lv: dict[int, np.ndarray] = {}
                wd_lv: dict[int, np.ndarray] = {}
                for lv in ALL_PL_LEVELS:
                    if f"u{lv}" in fields and f"v{lv}" in fields:
                        u_l, v_l = fields[f"u{lv}"], fields[f"v{lv}"]
                        w_lv[lv] = np.hypot(u_l, v_l) * 3.6
                        wd_lv[lv] = (np.rad2deg(np.arctan2(-u_l, -v_l)) + 360.0) % 360.0

                if h == 0:
                    tp_cum = np.zeros_like(t2m_c)
                    step_prec = np.zeros_like(t2m_c)
                    precip_rate = np.zeros_like(t2m_c)
                    swrad = np.zeros_like(t2m_c)
                else:
                    tp_cum = np.maximum(0.0, fields["precip"])
                    step_prec = np.maximum(0.0, tp_cum - prev_tp)
                    dt_h = max(1, h - prev_step)
                    precip_rate = (step_prec / float(dt_h)).astype(np.float32)
                    snow_cum = snow_cum + compute_snow_step_cm(
                        step_prec, t2m_c, rh2m, w10_kmh, [t_lv.get(925), t_lv.get(850), t_lv.get(700), t_lv.get(500)]
                    )
                    if "swrad" in fields:
                        swrad = np.maximum(0.0, (h * fields["swrad"] - prev_step * prev_asob) / dt_h)
                        prev_asob = fields["swrad"]
                    else:
                        swrad = np.full_like(t2m_c, np.nan)

                prev_tp = tp_cum
                prev_step = h
                if h in MAP_STEPS:
                    tp_cum_cache[h] = tp_cum.copy()
                    snow_cum_cache[h] = snow_cum.copy()

                series_by_var["t2m"][step_idx] = sampler.sample(t2m_c)
                series_by_var["td2m"][step_idx] = sampler.sample(td2m_c)
                series_by_var["rh2m"][step_idx] = sampler.sample(rh2m)
                series_by_var["mslp"][step_idx] = sampler.sample(mslp_hpa)
                series_by_var["precip"][step_idx] = sampler.sample(step_prec)
                series_by_var["w10"][step_idx] = sampler.sample(w10_kmh)
                series_by_var["wdir10"][step_idx] = sampler.sample(wdir10)
                series_by_var["swrad"][step_idx] = sampler.sample(swrad)
                if "gust10" in fields:
                    series_by_var["gust10"][step_idx] = sampler.sample(fields["gust10"] * 3.6)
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

                if h in MAP_STEPS:
                    precip_24h = np.maximum(0.0, tp_cum_cache[h] - tp_cum_cache[h - 24]) if (h >= 24 and (h - 24) in tp_cum_cache) else None
                    snow_24h = np.maximum(0.0, snow_cum_cache[h] - snow_cum_cache[h - 24]) if (h >= 24 and (h - 24) in snow_cum_cache) else None
                    snow_lvl = compute_snow_level_m(
                        t2m_c, rh2m, orog_grid,
                        [(gh_lv.get(925), t_lv.get(925)), (gh_lv.get(850), t_lv.get(850)), (gh_lv.get(700), t_lv.get(700)), (gh_lv.get(500), t_lv.get(500))],
                    )
                    render_step_maps(
                        "icon_eu", run_id, h, regridders,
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
                    for old_k in [k for k in tp_cum_cache if k < h - 24]:
                        del tp_cum_cache[old_k]
                        snow_cum_cache.pop(old_k, None)

                if h % 12 == 0:
                    print(f"[ICON-EU] +{h:03d}h tamamlandi.", flush=True)

        print(f"[ICON-EU] {len(map_upload_queue)} harita dosyasi R2'ye yukleniyor...", flush=True)
        upload_files_parallel(map_upload_queue, max_workers=12)

        print("[ICON-EU] TR ilceleri + EU sehirleri + run arsivi R2'ye yukleniyor...", flush=True)
        station_meta = upload_station_outputs(
            model="icon_eu",
            run_iso=f"{run_iso}:00Z",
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
        "model": "icon_eu",
        "label": "DWD ICON-EU (~6.5 km)",
        "runIso": f"{run_iso}:00Z",
        "runId": run_id,
        "maxStepHours": 120,
        "updatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "domains": {
            k: {"bbox": v["bbox"], "crs": "EPSG:3857", "width": v["width"], "height": v["height"]}
            for k, v in DOMAINS.items()
        },
        "stepsHours": sorted_map_steps,
        "layers": build_manifest_layers(sorted_map_steps, rendered_layers),
        "pathTemplate": f"v1/maps/icon_eu/{run_id}/{{domain}}/{{layer}}_f{{step3}}.{{ext}}",
        "stations": {**station_meta, "stepsHours": STATION_STEPS},
        "attribution": "DWD Open Data (CC BY 4.0) & GeoNames (CC BY 4.0)",
    }
    upload_json("v1/manifests/icon_eu.json", manifest, max_age=300)
    print(f"[ICON-EU] TAMAMLANDI! (+120h, {len(rendered_layers)} katman, {station_meta['stationCount']} nokta)", flush=True)


if __name__ == "__main__":
    main()
