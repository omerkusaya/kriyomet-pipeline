import io
import re
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import eccodes
import numpy as np
import requests

from core.ensemble_grid import build_ensemble_tile_plan, upload_ensemble_tiles

BASE_HOST = "https://dd.weather.gc.ca"
CROP_BBOX = (-13.0, 31.0, 49.0, 67.0)
STEPS = list(range(0, 241, 6))
_THREAD_LOCAL = threading.local()

VAR_PATTERNS = {
    "t2m": [r"^TMP_TGL_2m?$", r"^AirTemp_AGL-2m$"],
    "t850": [r"^TMP_ISBL_0?850$", r"^AirTemp_IsbL-0850$"],
    "mslp": [r"^PRMSL_MSL_0$", r"^Pres.*_MSL$"],
    "u10": [r"^UGRD_TGL_10m?$", r"^WindU_AGL-10m$"],
    "v10": [r"^VGRD_TGL_10m?$", r"^WindV_AGL-10m$"],
    "w10": [r"^WIND_TGL_10m?$", r"^WindSpeed_AGL-10m$"],
    "precip": [r"^APCP_SFC_0$", r"^Total[-_]?Precip.*_Sfc$", r"^Precip.*_Sfc$"],
}


def _get_session() -> requests.Session:
    if not hasattr(_THREAD_LOCAL, "session"):
        s = requests.Session()
        s.headers.update({"User-Agent": "Kriyomet-Pipeline/2.4 (ECCC GEPS Open Data)"})
        _THREAD_LOCAL.session = s
    return _THREAD_LOCAL.session


def _http_get(url: str, timeout: int = 45) -> bytes | None:
    sess = _get_session()
    for attempt in range(4):
        try:
            r = sess.get(url, timeout=timeout)
            if r.status_code == 200:
                return r.content
            if r.status_code == 404:
                return None
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt)
                continue
            return None
        except requests.RequestException:
            time.sleep(2 ** attempt)
    return None


def _list_files(url: str) -> list[str]:
    raw = _http_get(url, timeout=30)
    if not raw:
        return []
    return re.findall(r'href="([^"]+_allmbrs\.grib2)"', raw.decode("utf-8", errors="ignore"))


def detect_latest_run() -> tuple[datetime, str, dict[str, str]]:
    now = datetime.now(timezone.utc)
    base_hour = 12 if now.hour >= 12 else 0
    latest = now.replace(hour=base_hour, minute=0, second=0, microsecond=0)
    candidates = [latest - timedelta(hours=12 * i) for i in range(6)]

    for dt in candidates:
        ymd = dt.strftime("%Y%m%d")
        hh = f"{dt.hour:02d}"
        base_dir = f"{BASE_HOST}/{ymd}/WXO-DD/ensemble/geps/grib2/raw/{hh}"
        files_240 = _list_files(f"{base_dir}/240/")
        if len(files_240) < 5:
            continue

        sample_files = _list_files(f"{base_dir}/006/") + _list_files(f"{base_dir}/000/")
        token_to_tpl: dict[str, str] = {}
        ymdhh = f"{ymd}{hh}"
        for fn in sample_files:
            m = re.match(rf"^CMC_geps-raw_(.+)_(latlon0p5x0p5_{ymdhh}_P)\d+(_allmbrs\.grib2)$", fn)
            if m:
                token_to_tpl[m.group(1)] = f"CMC_geps-raw_{m.group(1)}_{m.group(2)}{{step3}}{m.group(3)}"

        discovered: dict[str, str] = {}
        for logical, pats in VAR_PATTERNS.items():
            for pat in pats:
                hit = next((tok for tok in token_to_tpl if re.match(pat, tok, re.I)), None)
                if hit:
                    discovered[logical] = token_to_tpl[hit]
                    break

        if "u10" in discovered and "v10" in discovered:
            discovered.pop("w10", None)

        if {"t2m", "t850", "mslp"}.issubset(discovered.keys()):
            print(f"[GEPS 0.5°] Run: {dt.strftime('%Y-%m-%d %H:%M UTC')} | Alanlar: {sorted(discovered.keys())}", flush=True)
            return dt, base_dir, discovered

    raise RuntimeError("ECCC GEPS 0.5° (+240h) tamamlanmis run bulunamadi.")


def _decode_all_members(raw_bytes: bytes, crop_cache: dict) -> tuple[dict[str, np.ndarray], str]:
    members_arr: dict[str, np.ndarray] = {}
    units_out = ""
    with tempfile.NamedTemporaryFile(suffix=".grib2") as tmp:
        tmp.write(raw_bytes)
        tmp.flush()
        with open(tmp.name, "rb") as f:
            while True:
                gid = eccodes.codes_grib_new_from_file(f)
                if gid is None:
                    break
                try:
                    units_out = eccodes.codes_get(gid, "units")
                    try:
                        pert = int(eccodes.codes_get(gid, "perturbationNumber"))
                    except Exception:
                        pert = 0
                    try:
                        dtype = eccodes.codes_get(gid, "dataType")
                    except Exception:
                        dtype = "cf" if pert == 0 else "pf"
                    mkey = "cf" if (dtype == "cf" or pert == 0) else f"pf{pert:02d}"

                    ni = int(eccodes.codes_get(gid, "Ni"))
                    nj = int(eccodes.codes_get(gid, "Nj"))
                    vals = eccodes.codes_get_values(gid).astype(np.float32)
                    if eccodes.codes_get(gid, "bitmapPresent") == 1:
                        vals[vals == eccodes.codes_get(gid, "missingValue")] = np.nan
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
                        crop_cache.update({
                            "lats": lats_asc[lat_mask],
                            "lons": lons_asc[lon_mask],
                            "lon_order": lon_order,
                            "lat_mask": lat_mask,
                            "lon_mask": lon_mask,
                        })

                    if flip_lat:
                        arr = arr[::-1, :]
                    members_arr[mkey] = arr[:, crop_cache["lon_order"]][crop_cache["lat_mask"], :][:, crop_cache["lon_mask"]]
                finally:
                    eccodes.codes_release(gid)
    return members_arr, units_out


def fetch_step(base_dir: str, templates: dict[str, str], step: int):
    step3 = f"{step:03d}"
    keys = [k for k in templates if not (k == "precip" and step == 0)]
    crop_cache: dict = {}
    decoded: dict[str, tuple[dict[str, np.ndarray], str]] = {}

    def _one(k: str):
        url = f"{base_dir}/{step3}/{templates[k].format(step3=step3)}"
        return k, _http_get(url)

    with ThreadPoolExecutor(max_workers=6) as pool:
        res = [f.result() for f in [pool.submit(_one, k) for k in keys]]

    for k, raw in res:
        if raw is not None:
            decoded[k] = _decode_all_members(raw, crop_cache)
    return step, crop_cache, decoded


def main():
    run_dt, base_dir, templates = detect_latest_run()
    run_iso = run_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    run_id = run_dt.strftime("%Y%m%d_%Hz")
    tiles = build_ensemble_tile_plan(grid_step_tr=0.50, grid_step_eu=0.50)
    print(f"[GEPS 0.5°] Kutu plani: {len(tiles)} kutu | {len(STEPS)} adim", flush=True)

    member_ids = None
    mem_index = {}
    lats_src = lons_src = None
    data_by_var = None
    prev_tp = None

    batch_size = 4
    for start in range(0, len(STEPS), batch_size):
        idxs = list(range(start, min(start + batch_size, len(STEPS))))
        with ThreadPoolExecutor(max_workers=batch_size) as pool:
            results = [f.result() for f in [pool.submit(fetch_step, base_dir, templates, STEPS[i]) for i in idxs]]

        for s_idx, (step, crop_cache, decoded) in zip(idxs, results):
            if not decoded:
                continue
            if member_ids is None and "t2m" in decoded:
                member_ids = sorted(decoded["t2m"][0].keys(), key=lambda x: (0 if x == "cf" else 1, x))
                mem_index = {m: i for i, m in enumerate(member_ids)}
                lats_src, lons_src = crop_cache["lats"], crop_cache["lons"]
                shape = (len(STEPS), len(member_ids), len(lats_src), len(lons_src))
                data_by_var = {k: np.full(shape, np.nan, dtype=np.float32) for k in ("t2m", "t850", "mslp", "w10", "precip", "snow")}
                prev_tp = np.zeros((len(member_ids), len(lats_src), len(lons_src)), dtype=np.float32)
                print(f"[GEPS 0.5°] {len(member_ids)} uye, izgara {len(lats_src)}x{len(lons_src)}", flush=True)

            for m, mi in mem_index.items():
                t2m_c = t850_c = None
                if "t2m" in decoded and m in decoded["t2m"][0]:
                    arr = decoded["t2m"][0][m]
                    t2m_c = arr - 273.15 if float(np.nanmedian(arr)) > 150.0 else arr
                    data_by_var["t2m"][s_idx, mi] = t2m_c
                if "t850" in decoded and m in decoded["t850"][0]:
                    arr = decoded["t850"][0][m]
                    t850_c = arr - 273.15 if float(np.nanmedian(arr)) > 150.0 else arr
                    data_by_var["t850"][s_idx, mi] = t850_c
                if "mslp" in decoded and m in decoded["mslp"][0]:
                    arr = decoded["mslp"][0][m]
                    data_by_var["mslp"][s_idx, mi] = arr / 100.0 if float(np.nanmedian(arr)) > 5000.0 else arr
                if "u10" in decoded and "v10" in decoded and m in decoded["u10"][0] and m in decoded["v10"][0]:
                    data_by_var["w10"][s_idx, mi] = np.hypot(decoded["u10"][0][m], decoded["v10"][0][m]) * 3.6
                elif "w10" in decoded and m in decoded["w10"][0]:
                    data_by_var["w10"][s_idx, mi] = decoded["w10"][0][m] * 3.6

                if step == 0:
                    data_by_var["precip"][s_idx, mi] = 0.0
                    data_by_var["snow"][s_idx, mi] = 0.0
                elif "precip" in decoded and m in decoded["precip"][0]:
                    p_arr, p_u = decoded["precip"][0][m], decoded["precip"][1]
                    tp_cum = np.maximum(0.0, p_arr * 1000.0 if p_u == "m" else p_arr)
                    step_prec = np.maximum(0.0, tp_cum - prev_tp[mi])
                    prev_tp[mi] = tp_cum
                    data_by_var["precip"][s_idx, mi] = step_prec
                    if t2m_c is not None:
                        f_snow = np.clip((1.5 - t2m_c) / 2.2, 0.0, 1.0)
                        if t850_c is not None:
                            f_snow = np.where(t850_c > 1.5, 0.0, f_snow)
                        slr = np.clip(12.0 + np.maximum(0.0, -t2m_c) * 0.6, 7.0, 18.0)
                        data_by_var["snow"][s_idx, mi] = (step_prec * f_snow * slr / 10.0).astype(np.float32)

        print(f"[GEPS 0.5°] +{STEPS[idxs[-1]]:03d}h tamamlandi.", flush=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        upload_ensemble_tiles(
            model_key="geps_05",
            label="ECCC GEPS 0.5° (21 Üye)",
            run_iso=run_iso,
            run_id=run_id,
            steps_hours=STEPS,
            member_ids=member_ids,
            lats_src=lats_src,
            lons_src=lons_src,
            data_by_var=data_by_var,
            tiles=tiles,
            tmpdir=tmpdir,
            attribution="ECCC MSC Open Data GEPS",
        )
    print(f"[GEPS 0.5°] TAMAMLANDI! ({len(tiles)} kutu, {len(member_ids)} uye)", flush=True)


if __name__ == "__main__":
    main()
