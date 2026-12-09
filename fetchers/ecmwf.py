import json
import os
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

MIRRORS = [
    ("gcs", "https://storage.googleapis.com/ecmwf-open-data"),
    ("cloudfront", "https://d2zvc0wgha4k2l.cloudfront.net"),
    ("ecmwf", "https://data.ecmwf.int/ecpds/home/opendata"),
]

DOMAINS = {
    "tr": {"bbox": [25.0, 35.0, 46.0, 43.0], "width": 1050, "height": 520},
    "eu": {"bbox": [-12.0, 32.0, 48.0, 66.0], "width": 1200, "height": 960},
}

CROP_BBOX = (-14.0, 30.0, 50.0, 68.0)

# Kademeli harita adımları (her h >= 24 için h-24 de kümede bulunur)
ALL_MAP_STEPS = (
    set(range(0, 49, 3))
    | set(range(54, 121, 6))
    | set(range(132, 241, 12))
    | set(range(264, 361, 24))
)

SFC_INSTANT = {"2t", "2d", "msl", "10u", "10v", "tcc"}
SFC_ACCUM = {"tp", "ssrd", "10fg", "10fg3"}
PL_PARAMS = {"t", "gh", "r"}
PL_LEVELS = {925, 850, 700, 500}
PL_LEVELS_STR = {str(lv) for lv in PL_LEVELS}

_THREAD_LOCAL = threading.local()


def _get_session() -> requests.Session:
    if not hasattr(_THREAD_LOCAL, "session"):
        s = requests.Session()
        s.headers.update({"User-Agent": "Kriyomet-Pipeline/2.1 (CC-BY-4.0 ECMWF Open Data)"})
        _THREAD_LOCAL.session = s
    return _THREAD_LOCAL.session


def _rel_path(run_dt: datetime, step: int, kind: str, ext: str) -> str:
    ymd = run_dt.strftime("%Y%m%d")
    hh = f"{run_dt.hour:02d}"
    # Cycle 50r1 (Mayıs 2026) itibarıyla 00/06/12/18Z tümü stream=oper altındadır
    return f"{ymd}/{hh}z/ifs/0p1/oper/{ymd}{hh}0000-{step}h-oper-fc-{kind}.{ext}"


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
    raise RuntimeError(f"Indirme basarisiz ({rel_path}): {last_err}")


def detect_latest_completed_run() -> tuple[list[tuple[str, str]], datetime, int]:
    """00/06/12/18Z arasında tamamlanmış en yeni run'ı bulur (00/12Z -> 360h, 06/18Z -> 144h)."""
    now = datetime.now(timezone.utc)
    base_hour = (now.hour // 6) * 6
    latest_candidate = now.replace(hour=base_hour, minute=0, second=0, microsecond=0)
    candidates = [latest_candidate - timedelta(hours=6 * i) for i in range(12)]

    sess = _get_session()
    for name, base in MIRRORS:
        for run_dt in candidates:
            max_step = 360 if run_dt.hour in (0, 12) else 144
            url = f"{base}/{_rel_path(run_dt, max_step, 'pl', 'index')}"
            try:
                r = sess.head(url, timeout=15)
                if r.status_code == 200:
                    ordered = [(name, base)] + [m for m in MIRRORS if m[0] != name]
                    print(
                        f"[ECMWF 0.1°] Kaynak: {name} | Run: {run_dt.strftime('%Y-%m-%d %H:%M UTC')} (+{max_step}h)",
                        flush=True,
                    )
                    return ordered, run_dt, max_step
            except requests.RequestException:
                continue
    raise RuntimeError("ECMWF 0.1° tamamlanmis run bulunamadi.")


def _fetch_selected_messages(
    mirrors: list[tuple[str, str]],
    run_dt: datetime,
    step: int,
    kind: str,
    want_params: set[str],
    want_levels: set[str] | None = None,
) -> list[bytes]:
    idx_bytes, _ = _http_get_with_fallback(mirrors, _rel_path(run_dt, step, kind, "index"))
    records = []
    for line in idx_bytes.decode("utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if rec.get("param") not in want_params:
            continue
        if want_levels is not None and str(rec.get("levelist", "")) not in want_levels:
            continue
        records.append((int(rec["_offset"]), int(rec["_length"])))

    if not records:
        return []

    records.sort(key=lambda x: x[0])
    spans: list[tuple[int, int, list[tuple[int, int]]]] = []
    for off, length in records:
        end = off + length
        if spans and (off - spans[-1][1]) <= 512 * 1024:
            s_start, s_end, items = spans[-1]
            items.append((off, length))
            spans[-1] = (s_start, max(s_end, end), items)
        else:
            spans.append((off, end, [(off, length)]))

    grib_rel = _rel_path(run_dt, step, kind, "grib2")
    messages: list[bytes] = []
    for s_start, s_end, items in spans:
        buf, status = _http_get_with_fallback(
            mirrors, grib_rel, headers={"Range": f"bytes={s_start}-{s_end - 1}"}
        )
        base_off = 0 if status == 200 else s_start
        for off, length in items:
            rel_start = off - base_off
            messages.append(buf[rel_start : rel_start + length])
    return messages


def _decode_messages_cropped(messages: list[bytes]) -> tuple[np.ndarray, np.ndarray, dict]:
    west, south, east, north = CROP_BBOX
    lats_crop = lons_crop = lat_mask = lon_order = lon_mask = None
    fields: dict[tuple[str, str, int], tuple[np.ndarray, str]] = {}

    for raw_msg in messages:
        gid = eccodes.codes_new_from_message(raw_msg)
        try:
            short = eccodes.codes_get(gid, "shortName")
            levtype = eccodes.codes_get(gid, "typeOfLevel")
            level = int(eccodes.codes_get(gid, "level"))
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
            fields[(short, levtype, level)] = (arr, units)
        finally:
            eccodes.codes_release(gid)

    return lats_crop, lons_crop, fields


def fetch_step(mirrors: list[tuple[str, str]], run_dt: datetime, step: int):
    sfc_params = SFC_INSTANT | ({"z"} if step == 0 else SFC_ACCUM)
    sfc_msgs = _fetch_selected_messages(mirrors, run_dt, step, "sfc", sfc_params)
    pl_msgs = _fetch_selected_messages(mirrors, run_dt, step, "pl", PL_PARAMS, PL_LEVELS_STR)
    lats, lons, fields = _decode_messages_cropped(sfc_msgs + pl_msgs)
    return step, lats, lons, fields


def _get_field(fields: dict, short_names: list[str], level: int | None = None):
    for (s, _lt, lv), (arr, units) in fields.items():
        if s in short_names and (level is None or lv == level):
            return arr, units
    return None, ""


def compute_rh_percent(t_c: np.ndarray, td_c: np.ndarray) -> np.ndarray:
    rh = 100.0 * np.exp((17.625 * td_c) / (243.04 + td_c) - (17.625 * t_c) / (243.04 + t_c))
    return np.clip(rh, 0.0, 100.0).astype(np.float32)


def main():
    mirrors, run_dt, max_step = detect_latest_completed_run()
    run_iso = run_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    run_id = run_dt.strftime("%Y%m%d_%Hz")

    if max_step == 360:
        station_steps = list(range(0, 145, 3)) + list(range(150, 361, 6))  # 85 adım (15 gün)
    else:
        station_steps = list(range(0, 145, 3))  # 49 adım (6 gün)
    map_steps = {h for h in ALL_MAP_STEPS if h <= max_step}

    stations = build_station_catalog()
    n_st = len(stations)
    n_steps = len(station_steps)
    print(f"[ECMWF 0.1°] Katalog: {n_st} konum | {n_steps} istasyon adimi | {len(map_steps)} harita adimi", flush=True)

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
    prev_ssrd_grid = None
    prev_step = 0
    map_upload_queue: list[tuple[str, str, str, int]] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        batch_size = 8
        for start in range(0, n_steps, batch_size):
            batch_indices = list(range(start, min(start + batch_size, n_steps)))
            with ThreadPoolExecutor(max_workers=batch_size) as pool:
                futs = [pool.submit(fetch_step, mirrors, run_dt, station_steps[i]) for i in batch_indices]
                results = [f.result() for f in futs]

            for step_idx, (step, lats, lons, fields) in zip(batch_indices, results):
                if regridders is None:
                    regridders = {
                        name: RegularLatLonRegridder(lats, lons, cfg["bbox"], cfg["width"], cfg["height"])
                        for name, cfg in DOMAINS.items()
                    }
                    sampler = RegularGridStationSampler(lats, lons, stations)
                    print(f"[ECMWF 0.1°] Kirpilmis izgaralar hazir: {len(lats)}x{len(lons)}", flush=True)

                if step == 0:
                    z_sfc, _ = _get_field(fields, ["z", "orog"], level=0)
                    if z_sfc is not None:
                        model_elev_m = (sampler.sample(z_sfc) / 9.80665).astype(np.float32)

                t2m_raw, _ = _get_field(fields, ["2t", "t2m"])
                td2m_raw, _ = _get_field(fields, ["2d", "d2m"])
                msl_raw, _ = _get_field(fields, ["msl", "prmsl"])
                u10_raw, _ = _get_field(fields, ["10u", "u10"])
                v10_raw, _ = _get_field(fields, ["10v", "v10"])
                tcc_raw, tcc_u = _get_field(fields, ["tcc"])
                gust_raw, _ = _get_field(fields, ["10fg3", "fg310", "10fg", "fg10"])

                t2m_c = t2m_raw - 273.15
                td2m_c = td2m_raw - 273.15
                rh2m = compute_rh_percent(t2m_c, td2m_c)
                mslp_hpa = msl_raw / 100.0
                w10_kmh = np.hypot(u10_raw, v10_raw) * 3.6
                wdir10 = (np.rad2deg(np.arctan2(-u10_raw, -v10_raw)) + 360.0) % 360.0
                tcc_pct = tcc_raw * 100.0 if (tcc_u in ("(0 - 1)", "1") or float(np.nanmax(tcc_raw)) <= 1.05) else tcc_raw

                if step == 0:
                    tp_cum = np.zeros_like(t2m_c)
                    step_prec = np.zeros_like(t2m_c)
                    swrad = np.zeros_like(t2m_c)
                    prev_ssrd_grid = np.zeros_like(t2m_c)
                else:
                    tp_raw, tp_u = _get_field(fields, ["tp"])
                    tp_cum = tp_raw * 1000.0 if tp_u == "m" else tp_raw
                    step_prec = np.maximum(0.0, tp_cum - prev_tp_grid)

                    ssrd_raw, _ = _get_field(fields, ["ssrd"])
                    dt_sec = max(1, (step - prev_step) * 3600)
                    swrad = np.maximum(0.0, (ssrd_raw - prev_ssrd_grid) / dt_sec) if ssrd_raw is not None else np.zeros_like(t2m_c)
                    prev_ssrd_grid = ssrd_raw if ssrd_raw is not None else prev_ssrd_grid

                prev_tp_grid = tp_cum
                prev_step = step
                if step in map_steps:
                    tp_cum_cache[step] = tp_cum.copy()

                t850_raw, _ = _get_field(fields, ["t"], level=850)
                t850_c = t850_raw - 273.15
                gh500_raw, _ = _get_field(fields, ["gh"], level=500)

                series_by_var["t2m"][step_idx] = sampler.sample(t2m_c)
                series_by_var["td2m"][step_idx] = sampler.sample(td2m_c)
                series_by_var["rh2m"][step_idx] = sampler.sample(rh2m)
                series_by_var["mslp"][step_idx] = sampler.sample(mslp_hpa)
                series_by_var["precip"][step_idx] = sampler.sample(step_prec)
                series_by_var["w10"][step_idx] = sampler.sample(w10_kmh)
                series_by_var["wdir10"][step_idx] = sampler.sample(wdir10)
                series_by_var["tcc"][step_idx] = sampler.sample(tcc_pct)
                series_by_var["swrad"][step_idx] = sampler.sample(swrad)
                if gust_raw is not None:
                    series_by_var["gust10"][step_idx] = sampler.sample(gust_raw * 3.6)

                for lv in PL_LEVELS:
                    t_lv, _ = _get_field(fields, ["t"], level=lv)
                    gh_lv, _ = _get_field(fields, ["gh"], level=lv)
                    if t_lv is not None:
                        series_by_var[f"t{lv}"][step_idx] = sampler.sample(t_lv - 273.15)
                    if gh_lv is not None:
                        series_by_var[f"gh{lv}"][step_idx] = sampler.sample(gh_lv)
                for lv in (850, 700):
                    r_lv, _ = _get_field(fields, ["r"], level=lv)
                    if r_lv is not None:
                        series_by_var[f"rh{lv}"][step_idx] = sampler.sample(r_lv)

                if step in map_steps:
                    precip_24h = None
                    if step >= 24 and (step - 24) in tp_cum_cache:
                        precip_24h = np.maximum(0.0, tp_cum_cache[step] - tp_cum_cache[step - 24])

                    for dom_name, reg in regridders.items():
                        prefix = f"v1/maps/ecmwf_01/{run_id}/{dom_name}"

                        p_t850 = os.path.join(tmpdir, f"{dom_name}_t850_f{step:03d}.webp")
                        colorize_to_webp(reg.apply(t850_c), "t850", p_t850)
                        map_upload_queue.append((p_t850, f"{prefix}/t850_f{step:03d}.webp", "image/webp", 21600))

                        p_t2m = os.path.join(tmpdir, f"{dom_name}_t2m_f{step:03d}.webp")
                        colorize_to_webp(reg.apply(t2m_c), "t2m", p_t2m)
                        map_upload_queue.append((p_t2m, f"{prefix}/t2m_f{step:03d}.webp", "image/webp", 21600))

                        p_mslp = os.path.join(tmpdir, f"{dom_name}_mslp_f{step:03d}.geojson")
                        export_contours_geojson(reg.apply(mslp_hpa), reg.lons, reg.lats, p_mslp, step=4, prop_name="hpa")
                        map_upload_queue.append((p_mslp, f"{prefix}/mslp_f{step:03d}.geojson", "application/geo+json", 21600))

                        if gh500_raw is not None:
                            p_z500 = os.path.join(tmpdir, f"{dom_name}_z500_f{step:03d}.geojson")
                            export_contours_geojson(reg.apply(gh500_raw / 10.0), reg.lons, reg.lats, p_z500, step=4, prop_name="dam")
                            map_upload_queue.append((p_z500, f"{prefix}/z500_f{step:03d}.geojson", "application/geo+json", 21600))

                        if precip_24h is not None:
                            p_prec = os.path.join(tmpdir, f"{dom_name}_precip_24h_f{step:03d}.webp")
                            colorize_to_webp(reg.apply(precip_24h), "precip_24h", p_prec)
                            map_upload_queue.append((p_prec, f"{prefix}/precip_24h_f{step:03d}.webp", "image/webp", 21600))

                    for old_k in [k for k in tp_cum_cache if k < step - 24]:
                        del tp_cum_cache[old_k]

            print(f"[ECMWF 0.1°] Adim +{station_steps[batch_indices[-1]]:03d}h tamamlandi.", flush=True)

        print(f"[ECMWF 0.1°] {len(map_upload_queue)} harita dosyasi R2'ye yukleniyor...", flush=True)
        upload_files_parallel(map_upload_queue, max_workers=12)

        print("[ECMWF 0.1°] TR ilceleri + EU sehirleri R2'ye yukleniyor...", flush=True)
        station_meta = upload_station_outputs(
            model="ecmwf_01",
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
        "schemaVersion": "1.0",
        "model": "ecmwf_01",
        "label": "ECMWF IFS 0.1° (~9 km)",
        "runIso": run_iso,
        "runId": run_id,
        "maxStepHours": max_step,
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
        "pathTemplate": f"v1/maps/ecmwf_01/{run_id}/{{domain}}/{{layer}}_f{{step3}}.{{ext}}",
        "stations": {**station_meta, "stepsHours": station_steps},
        "attribution": "ECMWF Open Data (CC BY 4.0) & GeoNames (CC BY 4.0)",
    }
    upload_json("v1/manifests/ecmwf_01.json", manifest, max_age=300)
    print(f"[ECMWF 0.1°] TAMAMLANDI! (+{max_step}h, {station_meta['stationCount']} nokta)", flush=True)


if __name__ == "__main__":
    main()
