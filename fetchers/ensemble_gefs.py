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

MIRRORS = [
    ("aws", "https://noaa-gefs-pds.s3.amazonaws.com"),
    ("nomads", "https://nomads.ncep.noaa.gov/pub/data/nccf/com/gens/prod"),
]

CROP_BBOX = (-13.0, 31.0, 49.0, 67.0)
STEPS = list(range(0, 241, 6))  # 41 adım, her 6 saatlik APCP kayıpsız toplanır
MEMBERS = ["gec00"] + [f"gep{i:02d}" for i in range(1, 31)]
_THREAD_LOCAL = threading.local()


def _get_session() -> requests.Session:
    if not hasattr(_THREAD_LOCAL, "session"):
        s = requests.Session()
        s.headers.update({"User-Agent": "Kriyomet-Pipeline/2.4 (NOAA GEFS Open Data)"})
        _THREAD_LOCAL.session = s
    return _THREAD_LOCAL.session


def _rel_path(run_dt: datetime, member: str, step: int, idx: bool = False) -> str:
    ymd = run_dt.strftime("%Y%m%d")
    hh = f"{run_dt.hour:02d}"
    ext = ".idx" if idx else ""
    return f"gefs.{ymd}/{hh}/atmos/pgrb2ap5/{member}.t{hh}z.pgrb2a.0p50.f{step:03d}{ext}"


def _http_get(mirrors: list[tuple[str, str]], rel: str, headers: dict | None = None) -> tuple[bytes, int]:
    sess = _get_session()
    last_err = None
    for name, base in mirrors:
        url = f"{base}/{rel}"
        for attempt in range(4):
            try:
                r = sess.get(url, headers=headers, timeout=45)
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
    raise RuntimeError(f"GEFS indirme basarisiz ({rel}): {last_err}")


def detect_latest_run() -> tuple[list[tuple[str, str]], datetime]:
    now = datetime.now(timezone.utc)
    base_hour = 12 if now.hour >= 12 else 0
    latest = now.replace(hour=base_hour, minute=0, second=0, microsecond=0)
    candidates = [latest - timedelta(hours=12 * i) for i in range(6)]

    sess = _get_session()
    for name, base in MIRRORS:
        for dt in candidates:
            url = f"{base}/{_rel_path(dt, 'gep30', 240, idx=True)}"
            try:
                if sess.head(url, timeout=15).status_code == 200:
                    ordered = [(name, base)] + [m for m in MIRRORS if m[0] != name]
                    print(f"[GEFS 0.5°] Kaynak: {name} | Run: {dt.strftime('%Y-%m-%d %H:%M UTC')}", flush=True)
                    return ordered, dt
            except requests.RequestException:
                continue
    raise RuntimeError("NOAA GEFS 0.5° (+240h) tamamlanmis run bulunamadi.")


def _parse_idx(idx_text: str, step: int) -> list[tuple[str, int, int | None]]:
    raw = []
    for line in idx_text.splitlines():
        parts = line.strip().split(":")
        if len(parts) < 6:
            continue
        try:
            raw.append((int(parts[1]), parts[3], parts[4], parts[5]))
        except ValueError:
            continue

    selected: dict[str, tuple[int, int | None]] = {}
    apcp_cands: list[tuple[int, int, int, int | None]] = []

    for i, (start, var, level, fcst) in enumerate(raw):
        end = raw[i + 1][0] - 1 if i + 1 < len(raw) else None
        tag = None
        if var == "TMP" and level == "2 m above ground":
            tag = "t2m"
        elif var == "TMP" and level == "850 mb":
            tag = "t850"
        elif var == "PRMSL" and level == "mean sea level":
            tag = "mslp"
        elif var == "UGRD" and level == "10 m above ground":
            tag = "u10"
        elif var == "VGRD" and level == "10 m above ground":
            tag = "v10"
        elif var == "CSNOW" and level == "surface":
            tag = "csnow"
        elif var == "APCP" and level == "surface" and step > 0:
            m = re.search(r"(\d+)-(\d+)\s+hour\s+acc", fcst)
            if m and int(m.group(2)) == step:
                apcp_cands.append((int(m.group(1)), int(m.group(2)), start, end))
            continue

        if tag and tag not in selected:
            selected[tag] = (start, end)

    if apcp_cands:
        # 6 saatlik adımlarda tam 6h birikimi önceliklendir (ör. 12-18 hour acc)
        exact_6h = [c for c in apcp_cands if (c[1] - c[0]) == 6]
        chosen = exact_6h[0] if exact_6h else min(apcp_cands, key=lambda c: c[1] - c[0])
        selected["apcp"] = (chosen[2], chosen[3])

    return [(t, s, e) for t, (s, e) in selected.items()]


def fetch_member_step(mirrors: list[tuple[str, str]], run_dt: datetime, member: str, step: int):
    idx_bytes, _ = _http_get(mirrors, _rel_path(run_dt, member, step, idx=True))
    recs = _parse_idx(idx_bytes.decode("utf-8", errors="ignore"), step)
    recs.sort(key=lambda x: x[1])

    spans: list[tuple[int, int | None, list[tuple[str, int, int | None]]]] = []
    for tag, start, end in recs:
        if spans and spans[-1][1] is not None and (start - spans[-1][1]) <= 256 * 1024:
            s0, e0, items = spans[-1]
            items.append((tag, start, end))
            spans[-1] = (s0, None if end is None else max(e0, end), items)
        else:
            spans.append((start, end, [(tag, start, end)]))

    grib_rel = _rel_path(run_dt, member, step, idx=False)
    west, south, east, north = CROP_BBOX
    lats_crop = lons_crop = lat_mask = lon_order = lon_mask = None
    out: dict[str, np.ndarray] = {}

    for s0, e0, items in spans:
        hdr = f"bytes={s0}-" if e0 is None else f"bytes={s0}-{e0}"
        buf, status = _http_get(mirrors, grib_rel, headers={"Range": hdr})
        base = 0 if status == 200 else s0
        for tag, start, end in items:
            raw_msg = buf[start - base : (None if end is None else end - base + 1)]
            gid = eccodes.codes_new_from_message(raw_msg)
            try:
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
                out[tag] = arr[:, lon_order][lat_mask, :][:, lon_mask]
            finally:
                eccodes.codes_release(gid)

    return member, lats_crop, lons_crop, out


def _estimate_snow_cm(precip_mm: np.ndarray, t2m_c: np.ndarray, t850_c: np.ndarray | None, csnow: np.ndarray | None) -> np.ndarray:
    if csnow is not None:
        f_snow = np.clip(csnow, 0.0, 1.0)
    else:
        f_snow = np.clip((1.5 - t2m_c) / 2.2, 0.0, 1.0)
        if t850_c is not None:
            f_snow = np.where(t850_c > 1.5, 0.0, f_snow)
    slr = np.clip(12.0 + np.maximum(0.0, -t2m_c) * 0.6, 7.0, 18.0)
    return (np.maximum(0.0, precip_mm) * f_snow * slr / 10.0).astype(np.float32)


def main():
    mirrors, run_dt = detect_latest_run()
    run_iso = run_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    run_id = run_dt.strftime("%Y%m%d_%Hz")
    tiles = build_ensemble_tile_plan(grid_step_tr=0.50, grid_step_eu=0.50)
    print(f"[GEFS 0.5°] Kutu plani: {len(tiles)} kutu | {len(MEMBERS)} uye | {len(STEPS)} adim", flush=True)

    mem_ids = ["cf"] + [f"pf{i:02d}" for i in range(1, 31)]
    lats_src = lons_src = None
    data_by_var = None

    for s_idx, step in enumerate(STEPS):
        with ThreadPoolExecutor(max_workers=12) as pool:
            futs = [pool.submit(fetch_member_step, mirrors, run_dt, m, step) for m in MEMBERS]
            results = [f.result() for f in futs]

        for mi, (_m, lats, lons, fields) in enumerate(results):
            if data_by_var is None:
                lats_src, lons_src = lats, lons
                shape = (len(STEPS), len(MEMBERS), len(lats), len(lons))
                data_by_var = {k: np.full(shape, np.nan, dtype=np.float32) for k in ("t2m", "t850", "mslp", "w10", "precip", "snow")}

            t2m_c = fields["t2m"] - 273.15 if "t2m" in fields else None
            t850_c = fields["t850"] - 273.15 if "t850" in fields else None
            if t2m_c is not None:
                data_by_var["t2m"][s_idx, mi] = t2m_c
            if t850_c is not None:
                data_by_var["t850"][s_idx, mi] = t850_c
            if "mslp" in fields:
                data_by_var["mslp"][s_idx, mi] = fields["mslp"] / 100.0
            if "u10" in fields and "v10" in fields:
                data_by_var["w10"][s_idx, mi] = np.hypot(fields["u10"], fields["v10"]) * 3.6

            if step == 0:
                data_by_var["precip"][s_idx, mi] = 0.0
                data_by_var["snow"][s_idx, mi] = 0.0
            elif "apcp" in fields:
                prec = np.maximum(0.0, fields["apcp"])
                data_by_var["precip"][s_idx, mi] = prec
                if t2m_c is not None:
                    data_by_var["snow"][s_idx, mi] = _estimate_snow_cm(prec, t2m_c, t850_c, fields.get("csnow"))

        if step % 24 == 0:
            print(f"[GEFS 0.5°] +{step:03d}h tamamlandi.", flush=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        upload_ensemble_tiles(
            model_key="gefs_05",
            label="NOAA GEFS 0.5° (31 Üye)",
            run_iso=run_iso,
            run_id=run_id,
            steps_hours=STEPS,
            member_ids=mem_ids,
            lats_src=lats_src,
            lons_src=lons_src,
            data_by_var=data_by_var,
            tiles=tiles,
            tmpdir=tmpdir,
            attribution="NOAA GEFS Open Data (Public Domain)",
        )
    print(f"[GEFS 0.5°] TAMAMLANDI! ({len(tiles)} kutu, {len(mem_ids)} uye)", flush=True)


if __name__ == "__main__":
    main()
