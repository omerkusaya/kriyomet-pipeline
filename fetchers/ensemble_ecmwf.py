import json
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import eccodes
import numpy as np
import requests

from core.ensemble_grid import build_ensemble_tile_plan, upload_ensemble_tiles

MIRRORS = [
    ("gcs", "https://storage.googleapis.com/ecmwf-open-data"),
    ("cloudfront", "https://d2zvc0wgha4k2l.cloudfront.net"),
    ("ecmwf", "https://data.ecmwf.int/forecasts"),
]

CROP_BBOX = (-13.0, 31.0, 49.0, 67.0)
# 10 gün (240s): ilk 6 gün 6 saatlik, 6-10. gün 12 saatlik = 33 adım
STEPS = list(range(0, 145, 6)) + list(range(156, 241, 12))
WANT_SFC = {"2t", "msl", "10u", "10v", "tp", "sf"}
_THREAD_LOCAL = threading.local()


def _get_session() -> requests.Session:
    if not hasattr(_THREAD_LOCAL, "session"):
        s = requests.Session()
        s.headers.update({"User-Agent": "Kriyomet-Pipeline/2.4 (ECMWF ENS CC-BY-4.0)"})
        _THREAD_LOCAL.session = s
    return _THREAD_LOCAL.session


def _rel_path(run_dt: datetime, step: int, ext: str) -> str:
    ymd = run_dt.strftime("%Y%m%d")
    hh = f"{run_dt.hour:02d}"
    return f"{ymd}/{hh}z/ifs/0p25/enfo/{ymd}{hh}0000-{step}h-enfo-ef.{ext}"


def _http_get(mirrors: list[tuple[str, str]], rel: str, headers: dict | None = None) -> tuple[bytes, int]:
    sess = _get_session()
    last_err = None
    for name, base in mirrors:
        url = f"{base}/{rel}"
        for attempt in range(4):
            try:
                r = sess.get(url, headers=headers, timeout=60)
                if r.status_code in (200, 206):
                    return r.content, r.status_code
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(2 ** attempt)
                    continue
                last_err = RuntimeError(f"{name} HTTP {r.status_code}")
                break
            except requests.RequestException as exc:
                last_err = exc
                time.sleep(2 ** attempt)
    raise RuntimeError(f"ECMWF ENS indirme basarisiz ({rel}): {last_err}")


def detect_latest_run() -> tuple[list[tuple[str, str]], datetime]:
    now = datetime.now(timezone.utc)
    base_hour = 12 if now.hour >= 12 else 0
    latest = now.replace(hour=base_hour, minute=0, second=0, microsecond=0)
    candidates = [latest - timedelta(hours=12 * i) for i in range(6)]

    sess = _get_session()
    for name, base in MIRRORS:
        for dt in candidates:
            url = f"{base}/{_rel_path(dt, 240, 'index')}"
            try:
                if sess.head(url, timeout=15).status_code == 200:
                    ordered = [(name, base)] + [m for m in MIRRORS if m[0] != name]
                    print(f"[ECMWF ENS] Kaynak: {name} | Run: {dt.strftime('%Y-%m-%d %H:%M UTC')}", flush=True)
                    return ordered, dt
            except requests.RequestException:
                continue
    raise RuntimeError("ECMWF ENS 0.25° (+240h) tamamlanmis run bulunamadi.")


def fetch_step(mirrors: list[tuple[str, str]], run_dt: datetime, step: int):
    idx_bytes, _ = _http_get(mirrors, _rel_path(run_dt, step, "index"))
    records: list[tuple[int, int]] = []
    for line in idx_bytes.decode("utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        param = rec.get("param")
        levtype = rec.get("levtype")
        is_want = (levtype == "sfc" and param in WANT_SFC) or (
            levtype == "pl" and param == "t" and str(rec.get("levelist", "")) == "850"
        )
        if is_want:
            records.append((int(rec["_offset"]), int(rec["_length"])))

    records.sort(key=lambda x: x[0])
    spans: list[tuple[int, int, list[tuple[int, int]]]] = []
    for off, length in records:
        end = off + length
        if spans and (off - spans[-1][1]) <= 1024 * 1024:
            s_start, s_end, items = spans[-1]
            items.append((off, length))
            spans[-1] = (s_start, max(s_end, end), items)
        else:
            spans.append((off, end, [(off, length)]))

    grib_rel = _rel_path(run_dt, step, "grib2")
    west, south, east, north = CROP_BBOX
    lats_crop = lons_crop = lat_mask = lon_order = lon_mask = None
    decoded: dict[tuple[str, str], np.ndarray] = {}

    for s_start, s_end, items in spans:
        buf, status = _http_get(mirrors, grib_rel, headers={"Range": f"bytes={s_start}-{s_end - 1}"})
        base_off = 0 if status == 200 else s_start
        for off, length in items:
            raw_msg = buf[off - base_off : off - base_off + length]
            gid = eccodes.codes_new_from_message(raw_msg)
            try:
                short = eccodes.codes_get(gid, "shortName")
                levtype = eccodes.codes_get(gid, "typeOfLevel")
                level = int(eccodes.codes_get(gid, "level"))
                dtype = eccodes.codes_get(gid, "dataType")
                pert = int(eccodes.codes_get(gid, "perturbationNumber")) if dtype == "pf" else 0
                mem_key = "cf" if dtype == "cf" else f"pf{pert:02d}"

                if levtype == "isobaricInhPa" and level == 850 and short == "t":
                    vkey = "t850"
                elif short in ("2t", "t2m"):
                    vkey = "t2m"
                elif short in ("msl", "prmsl"):
                    vkey = "mslp"
                elif short in ("10u", "u10"):
                    vkey = "u10"
                elif short in ("10v", "v10"):
                    vkey = "v10"
                elif short == "tp":
                    vkey = "tp"
                elif short == "sf":
                    vkey = "sf"
                else:
                    continue

                ni = int(eccodes.codes_get(gid, "Ni"))
                nj = int(eccodes.codes_get(gid, "Nj"))
                vals = eccodes.codes_get_values(gid).astype(np.float32)
                if eccodes.codes_get(gid, "bitmapPresent") == 1:
                    vals[vals == eccodes.codes_get(gid, "missingValue")] = np.nan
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
                arr = arr[:, lon_order][lat_mask, :][:, lon_mask]
                decoded[(vkey, mem_key)] = arr
            finally:
                eccodes.codes_release(gid)

    return step, lats_crop, lons_crop, decoded


def main():
    mirrors, run_dt = detect_latest_run()
    run_iso = run_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    run_id = run_dt.strftime("%Y%m%d_%Hz")
    tiles = build_ensemble_tile_plan(grid_step_tr=0.25, grid_step_eu=0.50)
    print(f"[ECMWF ENS] Kutu plani: {len(tiles)} kutu | {len(STEPS)} adim", flush=True)

    member_ids = None
    mem_index = {}
    lats_src = lons_src = None
    data_by_var = None
    prev_tp = None
    prev_sf = None

    batch_size = 4
    for start in range(0, len(STEPS), batch_size):
        idxs = list(range(start, min(start + batch_size, len(STEPS))))
        with ThreadPoolExecutor(max_workers=batch_size) as pool:
            futs = [pool.submit(fetch_step, mirrors, run_dt, STEPS[i]) for i in idxs]
            results = [f.result() for f in futs]

        for s_idx, (step, lats, lons, decoded) in zip(idxs, results):
            if member_ids is None:
                found_mems = sorted({m for (_, m) in decoded.keys()}, key=lambda x: (0 if x == "cf" else 1, x))
                member_ids = found_mems
                mem_index = {m: i for i, m in enumerate(member_ids)}
                lats_src, lons_src = lats, lons
                shape = (len(STEPS), len(member_ids), len(lats), len(lons))
                data_by_var = {k: np.full(shape, np.nan, dtype=np.float32) for k in ("t2m", "t850", "mslp", "w10", "precip", "snow")}
                prev_tp = np.zeros((len(member_ids), len(lats), len(lons)), dtype=np.float32)
                prev_sf = np.zeros((len(member_ids), len(lats), len(lons)), dtype=np.float32)
                print(f"[ECMWF ENS] {len(member_ids)} uye, izgara {len(lats)}x{len(lons)}", flush=True)

            for m, mi in mem_index.items():
                if ("t2m", m) in decoded:
                    data_by_var["t2m"][s_idx, mi] = decoded[("t2m", m)] - 273.15
                if ("t850", m) in decoded:
                    data_by_var["t850"][s_idx, mi] = decoded[("t850", m)] - 273.15
                if ("mslp", m) in decoded:
                    data_by_var["mslp"][s_idx, mi] = decoded[("mslp", m)] / 100.0
                if ("u10", m) in decoded and ("v10", m) in decoded:
                    data_by_var["w10"][s_idx, mi] = np.hypot(decoded[("u10", m)], decoded[("v10", m)]) * 3.6
                if step == 0:
                    data_by_var["precip"][s_idx, mi] = 0.0
                    data_by_var["snow"][s_idx, mi] = 0.0
                else:
                    if ("tp", m) in decoded:
                        tp_mm = np.maximum(0.0, decoded[("tp", m)] * 1000.0)
                        data_by_var["precip"][s_idx, mi] = np.maximum(0.0, tp_mm - prev_tp[mi])
                        prev_tp[mi] = tp_mm
                    if ("sf", m) in decoded:
                        # sf (water equivalent m) -> yaklaşık 10:1 cm karşılığı (* 1000)
                        sf_cm = np.maximum(0.0, decoded[("sf", m)] * 1000.0)
                        data_by_var["snow"][s_idx, mi] = np.maximum(0.0, sf_cm - prev_sf[mi])
                        prev_sf[mi] = sf_cm

        print(f"[ECMWF ENS] +{STEPS[idxs[-1]]:03d}h tamamlandi.", flush=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        upload_ensemble_tiles(
            model_key="ecmwf_ens",
            label="ECMWF IFS ENS 0.25°",
            run_iso=run_iso,
            run_id=run_id,
            steps_hours=STEPS,
            member_ids=member_ids,
            lats_src=lats_src,
            lons_src=lons_src,
            data_by_var=data_by_var,
            tiles=tiles,
            tmpdir=tmpdir,
            attribution="ECMWF Open Data Ensemble (CC BY 4.0)",
        )
    print(f"[ECMWF ENS] TAMAMLANDI! ({len(tiles)} kutu, {len(member_ids)} uye)", flush=True)


if __name__ == "__main__":
    main()
