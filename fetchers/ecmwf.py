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

MIRRORS = [
    ("gcs", "https://storage.googleapis.com/ecmwf-open-data"),
    ("aws", "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com"),
    ("ecmwf", "https://data.ecmwf.int/forecasts"),
    ("cloudfront", "https://d2zvc0wgha4k2l.cloudfront.net"),
]

R2_PUBLIC_BASE = os.environ.get(
    "R2_PUBLIC_URL", "https://pub-ac6e8578a37544c58b85caf95c2f568a.r2.dev"
).rstrip("/")

DOMAINS = {
    "tr": {"bbox": [25.0, 35.0, 46.0, 43.0], "width": 1050, "height": 520},
    "eu": {"bbox": [-12.0, 32.0, 48.0, 66.0], "width": 1200, "height": 960},
}

CROP_BBOX = (-14.0, 30.0, 50.0, 68.0)

ALL_MAP_STEPS = (
    set(range(0, 49, 3))
    | set(range(54, 121, 6))
    | set(range(132, 241, 12))
    | set(range(264, 361, 24))
)

SFC_INSTANT = {"2t", "2d", "msl", "10u", "10v", "tcc", "mucape", "cape"}
SFC_ACCUM = {"tp", "ssrd", "10fg", "10fg3"}
PL_PARAMS = {"t", "gh", "r", "u", "v"}
PL_LEVELS = (925, 850, 700, 500, 300)
PL_LEVELS_STR = {str(lv) for lv in PL_LEVELS}

_THREAD_LOCAL = threading.local()


def _get_session() -> requests.Session:
    if not hasattr(_THREAD_LOCAL, "session"):
        s = requests.Session()
        s.headers.update({"User-Agent": "Kriyomet-Pipeline/2.5 (CC-BY-4.0 ECMWF Open Data)"})
        _THREAD_LOCAL.session = s
    return _THREAD_LOCAL.session


def _rel_path(run_dt: datetime, step: int, resol: str, kind: str, ext: str) -> str:
    ymd = run_dt.strftime("%Y%m%d")
    hh = f"{run_dt.hour:02d}"
    if resol == "0p1":
        return f"{ymd}/{hh}z/ifs/0p1/oper/{ymd}{hh}0000-{step}h-oper-fc-{kind}.{ext}"
    return f"{ymd}/{hh}z/ifs/0p25/oper/{ymd}{hh}0000-{step}h-oper-fc.{ext}"


def _probe_url(sess: requests.Session, url: str) -> tuple[bool, str]:
    try:
        r = sess.head(url, timeout=15, allow_redirects=True)
        if r.status_code == 200:
            return True, "200"
        if r.status_code in (403, 405, 501):
            r2 = sess.get(url, headers={"Range": "bytes=0-0"}, timeout=15, allow_redirects=True)
            if r2.status_code in (200, 206):
                return True, str(r2.status_code)
            return False, f"HEAD {r.status_code} / GET {r2.status_code}"
        return False, f"HTTP {r.status_code}"
    except requests.RequestException as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _http_get_with_fallback(mirrors: list[tuple[str, str]], rel_path: str, headers: dict | None = None) -> tuple[bytes, int]:
    sess = _get_session()
    last_err = None
    for name, base in mirrors:
        url = f"{base}/{rel_path}"
        for attempt in range(4):
            try:
                resp = sess.get(url, headers=headers, timeout=45, allow_redirects=True)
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


def _get_current_manifest() -> dict:
    try:
        r = _get_session().get(f"{R2_PUBLIC_BASE}/v1/manifests/ecmwf_01.json", timeout=10)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return {}


def detect_latest_completed_run() -> tuple[list[tuple[str, str]], datetime, int, str]:
    now = datetime.now(timezone.utc)
    base_hour = (now.hour // 6) * 6
    latest_candidate = now.replace(hour=base_hour, minute=0, second=0, microsecond=0)
    candidates = [latest_candidate - timedelta(hours=6 * i) for i in range(12)]

    sess = _get_session()
    sample_errors: dict[str, str] = {}
    for run_dt in candidates:
        max_step = 360 if run_dt.hour in (0, 12) else 144
        for resol in ("0p1", "0p25"):
            probe_kind = "pl" if resol == "0p1" else "all"
            rel = _rel_path(run_dt, max_step, resol, probe_kind, "index")
            for name, base in MIRRORS:
                url = f"{base}/{rel}"
                ok, info = _probe_url(sess, url)
                if ok:
                    ordered = [(name, base)] + [m for m in MIRRORS if m[0] != name]
                    res_tag = "0.1°" if resol == "0p1" else "0.25°"
                    print(
                        f"[ECMWF {res_tag}] Kaynak: {name} | Run: {run_dt.strftime('%Y-%m-%d %H:%M UTC')} (+{max_step}h)",
                        flush=True,
                    )
                    return ordered, run_dt, max_step, resol
                if name not in sample_errors:
                    sample_errors[name] = f"{info} ({url})"

    print(f"[ECMWF] Sistem UTC: {now.strftime('%Y-%m-%d %H:%M:%SZ')} | Aday sayisi: {len(candidates)}", flush=True)
    for m_name, err_msg in sample_errors.items():
        print(f"[ECMWF]   Ayna '{m_name}' ornek hata: {err_msg}", flush=True)
    raise RuntimeError("ECMWF (0.1° / 0.25°) tamamlanmis run bulunamadi.")


def _fetch_messages_from_index(
    mirrors: list[tuple[str, str]],
    idx_rel: str,
    grib_rel: str,
    matcher,
) -> list[bytes]:
    idx_bytes, _ = _http_get_with_fallback(mirrors, idx_rel)
    records = []
    for line in idx_bytes.decode("utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if matcher(rec):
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


def fetch_step(mirrors: list[tuple[str, str]], run_dt: datetime, step: int, resol: str):
    sfc_params = SFC_INSTANT | ({"z", "skt"} if step == 0 else SFC_ACCUM)

    if resol == "0p1":
        sfc_msgs = _fetch_messages_from_index(
            mirrors,
            _rel_path(run_dt, step, "0p1", "sfc", "index"),
            _rel_path(run_dt, step, "0p1", "sfc", "grib2"),
            lambda rec: rec.get("param") in sfc_params and rec.get("levtype") != "sol",
        )
        pl_msgs = _fetch_messages_from_index(
            mirrors,
            _rel_path(run_dt, step, "0p1", "pl", "index"),
            _rel_path(run_dt, step, "0p1", "pl", "grib2"),
            lambda rec: rec.get("param") in PL_PARAMS and str(rec.get("levelist", "")) in PL_LEVELS_STR,
        )
        all_msgs = sfc_msgs + pl_msgs
    else:
        def _match_0p25(rec: dict) -> bool:
            lt = rec.get("levtype", "")
            p = rec.get("param")
            if lt == "pl":
                return p in PL_PARAMS and str(rec.get("levelist", "")) in PL_LEVELS_STR
            if lt == "sol":
                return False
            return p in sfc_params

        all_msgs = _fetch_messages_from_index(
            mirrors,
            _rel_path(run_dt, step, "0p25", "all", "index"),
            _rel_path(run_dt, step, "0p25", "all", "grib2"),
            _match_0p25,
        )

    lats, lons, fields = _decode_messages_cropped(all_msgs)
    return step, lats, lons, fields


def _get_field(fields: dict, short_names: list[str], level: int | None = None):
    for name in short_names:
        for (s, _lt, lv), (arr, units) in fields.items():
            if s == name and (level is None or lv == level):
                return arr, units
    return None, ""


def compute_rh_percent(t_c: np.ndarray, td_c: np.ndarray) -> np.ndarray:
    rh = 100.0 * np.exp((17.625 * td_c) / (243.04 + td_c) - (17.625 * t_c) / (243.04 + t_c))
    return np.clip(rh, 0.0, 100.0).astype(np.float32)


def main():
    mirrors, run_dt, max_step, resol = detect_latest_completed_run()
    run_iso = run_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    run_id = run_dt.strftime("%Y%m%d_%Hz")
    res_tag = "0.1°" if resol == "0p1" else "0.25°"
    res_label = "ECMWF IFS 0.1° (~9 km)" if resol == "0p1" else "ECMWF IFS 0.25° (~25 km)"
    map_run_dir = run_id if resol == "0p1" else f"{run_id}_025"

    prev_manifest = _get_current_manifest()
    prev_run_iso = prev_manifest.get("runIso", "")
    prev_resol = prev_manifest.get("resolution") or ("0p25" if "0.25" in prev_manifest.get("label", "") else "0p1")
    prev_layers = prev_manifest.get("layers", {}) or {}
    force_run = os.environ.get("FORCE_RUN", "").strip().lower() in ("1", "true", "yes")

    if not force_run and prev_run_iso:
        if run_iso < prev_run_iso:
            print(f"[ECMWF {res_tag}] R2'de daha yeni run ({prev_run_iso}) zaten mevcut; atlandi.", flush=True)
            return
        if run_iso == prev_run_iso:
            if prev_resol == "0p1" and resol == "0p25":
                print(f"[ECMWF {res_tag}] {run_iso} zaten 0.1° olarak yayinda; geriye dusulmedi.", flush=True)
                return
            if prev_resol == resol and prev_layers.get("precip_rate", {}).get("multiPhase"):
                print(f"[ECMWF {res_tag}] {run_iso} ({resol}) zaten guncel; tekrar islenmedi.", flush=True)
                return

    station_steps = list(range(0, 145, 3)) + list(range(150, 361, 6)) if max_step == 360 else list(range(0, 145, 3))
    map_steps = {h for h in ALL_MAP_STEPS if h <= max_step}

    stations = build_station_catalog()
    n_st = len(stations)
    n_steps = len(station_steps)
    print(f"[ECMWF {res_tag}] Katalog: {n_st} konum | {n_steps} istasyon adimi | {len(map_steps)} harita adimi", flush=True)

    series_by_var = {v: np.full((n_steps, n_st), np.nan, dtype=np.float32) for v in STATION_VAR_NAMES}
    model_elev_m = np.full(n_st, np.nan, dtype=np.float32)

    regridders = None
    sampler = None
    orog_grid = None
    tp_cum_cache: dict[int, np.ndarray] = {}
    snow_cum_cache: dict[int, np.ndarray] = {}
    prev_tp_grid = None
    snow_cum = None
    prev_ssrd_grid = None
    prev_step = 0
    rendered_layers: set[str] = set()
    map_upload_queue: list[tuple[str, str, str, int]] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        batch_size = 8
        for start in range(0, n_steps, batch_size):
            batch_indices = list(range(start, min(start + batch_size, n_steps)))
            with ThreadPoolExecutor(max_workers=batch_size) as pool:
                futs = [pool.submit(fetch_step, mirrors, run_dt, station_steps[i], resol) for i in batch_indices]
                results = [f.result() for f in futs]

            for step_idx, (step, lats, lons, fields) in zip(batch_indices, results):
                if regridders is None:
                    regridders = {
                        name: RegularLatLonRegridder(lats, lons, cfg["bbox"], cfg["width"], cfg["height"])
                        for name, cfg in DOMAINS.items()
                    }
                    sampler = RegularGridStationSampler(lats, lons, stations)
                    print(f"[ECMWF {res_tag}] Kirpilmis izgaralar hazir: {len(lats)}x{len(lons)}", flush=True)

                if step == 0:
                    z_sfc, _ = _get_field(fields, ["z", "orog"], level=0)
                    if z_sfc is not None:
                        orog_grid = (z_sfc / 9.80665).astype(np.float32)
                        model_elev_m = sampler.sample(orog_grid).astype(np.float32)
                        skt_raw, _ = _get_field(fields, ["skt"])
                        if skt_raw is not None:
                            sea_pts = [
                                ("marmara", "Marmara Denizi", 40.70, 28.20),
                                ("west_blacksea", "Batı Karadeniz", 41.60, 31.50),
                                ("east_blacksea", "Doğu Karadeniz", 41.40, 39.50),
                                ("aegean", "Ege Denizi", 38.50, 26.10),
                                ("mediterranean", "Akdeniz", 36.30, 31.50),
                            ]
                            seas_out = {}
                            for key, label, slat, slon in sea_pts:
                                r_i = int(np.argmin(np.abs(lats - slat)))
                                c_i = int(np.argmin(np.abs(lons - slon)))
                                val_k = float(skt_raw[r_i, c_i])
                                if not np.isnan(val_k):
                                    seas_out[key] = {
                                        "name": label,
                                        "lat": slat,
                                        "lon": slon,
                                        "sst": round(val_k - 273.15, 1),
                                    }
                            upload_json(
                                "v1/marine/sst.json",
                                {
                                    "schemaVersion": "1.0",
                                    "source": f"ECMWF IFS {res_tag} (skt)",
                                    "runIso": run_iso,
                                    "updatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                    "seas": seas_out,
                                },
                                max_age=14400,
                            )

                t2m_raw, _ = _get_field(fields, ["2t", "t2m"])
                td2m_raw, _ = _get_field(fields, ["2d", "d2m"])
                msl_raw, _ = _get_field(fields, ["msl", "prmsl"])
                u10_raw, _ = _get_field(fields, ["10u", "u10"])
                v10_raw, _ = _get_field(fields, ["10v", "v10"])
                tcc_raw, tcc_u = _get_field(fields, ["tcc"])
                gust_raw, _ = _get_field(fields, ["10fg3", "fg310", "10fg", "fg10"])
                cape_raw, _ = _get_field(fields, ["mucape", "cape"])

                t2m_c = t2m_raw - 273.15
                td2m_c = td2m_raw - 273.15
                rh2m = compute_rh_percent(t2m_c, td2m_c)
                mslp_hpa = msl_raw / 100.0
                w10_kmh = np.hypot(u10_raw, v10_raw) * 3.6
                wdir10 = (np.rad2deg(np.arctan2(-u10_raw, -v10_raw)) + 360.0) % 360.0
                tcc_pct = np.clip(
                    tcc_raw * 100.0 if (tcc_u in ("(0 - 1)", "1") or float(np.nanmax(tcc_raw)) <= 1.05) else tcc_raw,
                    0.0, 100.0,
                )
                cape_val = np.maximum(0.0, cape_raw) if cape_raw is not None else None

                t_lv: dict[int, np.ndarray] = {}
                gh_lv: dict[int, np.ndarray] = {}
                rh_lv: dict[int, np.ndarray] = {}
                w_lv: dict[int, np.ndarray] = {}
                wd_lv: dict[int, np.ndarray] = {}
                for lv in PL_LEVELS:
                    t_raw, _ = _get_field(fields, ["t"], level=lv)
                    gh_raw, _ = _get_field(fields, ["gh"], level=lv)
                    r_raw, _ = _get_field(fields, ["r"], level=lv)
                    u_raw, _ = _get_field(fields, ["u"], level=lv)
                    v_raw, _ = _get_field(fields, ["v"], level=lv)
                    if t_raw is not None:
                        t_lv[lv] = t_raw - 273.15
                    if gh_raw is not None:
                        gh_lv[lv] = gh_raw
                    if r_raw is not None:
                        rh_lv[lv] = np.clip(r_raw, 0.0, 100.0)
                    if u_raw is not None and v_raw is not None:
                        w_lv[lv] = np.hypot(u_raw, v_raw) * 3.6
                        wd_lv[lv] = (np.rad2deg(np.arctan2(-u_raw, -v_raw)) + 360.0) % 360.0

                if step == 0:
                    tp_cum = np.zeros_like(t2m_c)
                    step_prec = np.zeros_like(t2m_c)
                    precip_rate = np.zeros_like(t2m_c)
                    snow_cum = np.zeros_like(t2m_c)
                    swrad = np.zeros_like(t2m_c)
                    prev_ssrd_grid = np.zeros_like(t2m_c)
                else:
                    tp_raw, tp_u = _get_field(fields, ["tp"])
                    tp_cum = tp_raw * 1000.0 if tp_u == "m" else tp_raw
                    step_prec = np.maximum(0.0, tp_cum - prev_tp_grid)
                    dt_h = max(1, step - prev_step)
                    precip_rate = (step_prec / float(dt_h)).astype(np.float32)
                    snow_cum = snow_cum + compute_snow_step_cm(
                        step_prec, t2m_c, rh2m, w10_kmh, [t_lv.get(925), t_lv.get(850), t_lv.get(700), t_lv.get(500)]
                    )

                    ssrd_raw, _ = _get_field(fields, ["ssrd"])
                    dt_sec = max(1, dt_h * 3600)
                    swrad = np.maximum(0.0, (ssrd_raw - prev_ssrd_grid) / dt_sec) if ssrd_raw is not None else np.zeros_like(t2m_c)
                    prev_ssrd_grid = ssrd_raw if ssrd_raw is not None else prev_ssrd_grid

                prev_tp_grid = tp_cum
                prev_step = step
                if step in map_steps:
                    tp_cum_cache[step] = tp_cum.copy()
                    snow_cum_cache[step] = snow_cum.copy()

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
                if cape_val is not None:
                    series_by_var["cape"][step_idx] = sampler.sample(cape_val)

                for lv in PL_LEVELS:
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
                    snow_lvl = compute_snow_level_m(
                        t2m_c, rh2m, orog_grid,
                        [(gh_lv.get(925), t_lv.get(925)), (gh_lv.get(850), t_lv.get(850)), (gh_lv.get(700), t_lv.get(700)), (gh_lv.get(500), t_lv.get(500))],
                    )
                    render_step_maps(
                        "ecmwf_01", map_run_dir, step, regridders,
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

            print(f"[ECMWF {res_tag}] Adim +{station_steps[batch_indices[-1]]:03d}h tamamlandi.", flush=True)

        print(f"[ECMWF {res_tag}] {len(map_upload_queue)} harita dosyasi R2'ye yukleniyor...", flush=True)
        upload_files_parallel(map_upload_queue, max_workers=12)

        print(f"[ECMWF {res_tag}] TR ilceleri + EU sehirleri + run arsivi R2'ye yukleniyor...", flush=True)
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
        "schemaVersion": "1.1",
        "model": "ecmwf_01",
        "label": res_label,
        "resolution": resol,
        "runIso": run_iso,
        "runId": run_id,
        "maxStepHours": max_step,
        "updatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "domains": {
            k: {"bbox": v["bbox"], "crs": "EPSG:3857", "width": v["width"], "height": v["height"]}
            for k, v in DOMAINS.items()
        },
        "stepsHours": sorted_map_steps,
        "layers": build_manifest_layers(sorted_map_steps, rendered_layers),
        "pathTemplate": f"v1/maps/ecmwf_01/{map_run_dir}/{{domain}}/{{layer}}_f{{step3}}.{{ext}}",
        "stations": {**station_meta, "stepsHours": station_steps},
        "attribution": "ECMWF Open Data (CC BY 4.0) & GeoNames (CC BY 4.0)",
    }
    upload_json("v1/manifests/ecmwf_01.json", manifest, max_age=300)
    print(f"[ECMWF {res_tag}] TAMAMLANDI! (+{max_step}h, {len(rendered_layers)} katman, {station_meta['stationCount']} nokta)", flush=True)


if __name__ == "__main__":
    main()
