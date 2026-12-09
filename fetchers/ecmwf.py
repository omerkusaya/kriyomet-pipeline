import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import eccodes
import numpy as np
from ecmwf.opendata import Client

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

DOMAINS = {
    "tr": {"bbox": [25.0, 35.0, 46.0, 43.0], "width": 1050, "height": 520},
    "eu": {"bbox": [-12.0, 32.0, 48.0, 66.0], "width": 1200, "height": 960},
}

# İşleme kırpma kutusu (global 3600x1801 -> 641x381'e düşürür, RAM < 200 MB kalır)
CROP_BBOX = (-14.0, 30.0, 50.0, 68.0)

# İstasyon zaman serisi: 0-144s 3 saatlik, 150-240s 6 saatlik (toplam 65 adım = 10 gün)
STATION_STEPS = list(range(0, 145, 3)) + list(range(150, 241, 6))

# Harita çizim adımları (WebP + GeoJSON)
MAP_STEPS = {0, 6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72, 84, 96, 108, 120, 144, 168, 192, 216, 240}

SFC_INSTANT = ["2t", "2d", "msl", "10u", "10v", "tcc"]
SFC_ACCUM = ["tp", "ssrd", "10fg"]
PL_PARAMS = ["t", "gh", "r"]
PL_LEVELS = [925, 850, 700, 500]


def create_client() -> tuple[Client, datetime]:
    """AWS aynasından en yeni tamamlanmış (+240h) 00Z/12Z 0.1° run'ını bulur; gerekirse ECMWF'e düşer."""
    for src in ("aws", "ecmwf"):
        try:
            client = Client(source=src, model="ifs", resol="0p1")
            latest_dt = client.latest(stream="oper", type="fc", levtype="sfc", step=240, param="2t")
            print(f"[ECMWF 0.1°] Kaynak: {src} | Run: {latest_dt.strftime('%Y-%m-%d %H:%M UTC')}")
            return client, latest_dt
        except Exception as exc:
            print(f"[ECMWF 0.1°] {src} kaynağında hata: {exc}")
    raise RuntimeError("ECMWF 0.1° (+240h) tamamlanmış run hiçbir aynada bulunamadı.")


def decode_grib_cropped(path: str) -> tuple[np.ndarray, np.ndarray, dict[tuple[str, str, int], tuple[np.ndarray, str]]]:
    """
    GRIB2 dosyasındaki tüm mesajları okur, boylamı [-180, 180) artan sıraya çevirir,
    enlemi artan (Güney->Kuzey) yapar ve CROP_BBOX alanına kırpar.
    """
    west, south, east, north = CROP_BBOX
    lats_crop = None
    lons_crop = None
    lat_mask = None
    lon_order = None
    lon_mask = None
    fields: dict[tuple[str, str, int], tuple[np.ndarray, str]] = {}

    with open(path, "rb") as f:
        while True:
            gid = eccodes.codes_grib_new_from_file(f)
            if gid is None:
                break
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

                if lats_crop is None:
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

                    lat_mask = (lats_asc >= south) & (lats_asc <= north)
                    lon_mask = (lons_asc >= west) & (lons_asc <= east)
                    lats_crop = lats_asc[lat_mask]
                    lons_crop = lons_asc[lon_mask]
                else:
                    lat1 = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
                    lat2 = float(eccodes.codes_get(gid, "latitudeOfLastGridPointInDegrees"))
                    flip_lat = lat1 > lat2

                if flip_lat:
                    arr = arr[::-1, :]
                arr = arr[:, lon_order]
                arr = arr[lat_mask, :][:, lon_mask]
                fields[(short, levtype, level)] = (arr, units)
            finally:
                eccodes.codes_release(gid)

    return lats_crop, lons_crop, fields


def fetch_step(client: Client, run_dt: datetime, step: int, tmpdir: str):
    """Tek bir zaman adımının -sfc ve -pl alanlarını byte-range ile indirir ve kırpar."""
    date_str = run_dt.strftime("%Y%m%d")
    time_hr = run_dt.hour
    sfc_path = os.path.join(tmpdir, f"sfc_{step:03d}.grib2")
    pl_path = os.path.join(tmpdir, f"pl_{step:03d}.grib2")

    sfc_params = SFC_INSTANT + (["z"] if step == 0 else SFC_ACCUM)
    client.retrieve(
        date=date_str,
        time=time_hr,
        stream="oper",
        type="fc",
        levtype="sfc",
        step=step,
        param=sfc_params,
        target=sfc_path,
    )
    client.retrieve(
        date=date_str,
        time=time_hr,
        stream="oper",
        type="fc",
        levtype="pl",
        levelist=PL_LEVELS,
        step=step,
        param=PL_PARAMS,
        target=pl_path,
    )

    lats, lons, sfc_fields = decode_grib_cropped(sfc_path)
    _, _, pl_fields = decode_grib_cropped(pl_path)

    os.remove(sfc_path)
    os.remove(pl_path)
    sfc_fields.update(pl_fields)
    return step, lats, lons, sfc_fields


def _get_field(fields: dict, short_names: list[str], level: int | None = None):
    for (s, _lt, lv), (arr, units) in fields.items():
        if s in short_names and (level is None or lv == level):
            return arr, units
    return None, ""


def compute_rh_percent(t_c: np.ndarray, td_c: np.ndarray) -> np.ndarray:
    rh = 100.0 * np.exp((17.625 * td_c) / (243.04 + td_c) - (17.625 * t_c) / (243.04 + t_c))
    return np.clip(rh, 0.0, 100.0).astype(np.float32)


def main():
    client, run_dt = create_client()
    run_iso = run_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    run_id = run_dt.strftime("%Y%m%d_%Hz")

    # 1. İstasyon kataloğunu derle (~973 TR ilçesi + 15 dağ + Avrupa şehirleri)
    stations = build_station_catalog()
    n_st = len(stations)
    n_steps = len(STATION_STEPS)
    print(f"[ECMWF 0.1°] Katalog hazir: {n_st} konum (TR + EU)")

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
        # 4 adım paralel indirip sırayla işle (birikimli tp/ssrd farkı için kronolojik sıra korunur)
        batch_size = 4
        for start in range(0, n_steps, batch_size):
            batch_indices = list(range(start, min(start + batch_size, n_steps)))
            with ThreadPoolExecutor(max_workers=batch_size) as pool:
                futs = [
                    pool.submit(fetch_step, client, run_dt, STATION_STEPS[i], tmpdir)
                    for i in batch_indices
                ]
                results = [f.result() for f in futs]

            for step_idx, (step, lats, lons, fields) in zip(batch_indices, results):
                if regridders is None:
                    regridders = {
                        name: RegularLatLonRegridder(lats, lons, cfg["bbox"], cfg["width"], cfg["height"])
                        for name, cfg in DOMAINS.items()
                    }
                    sampler = RegularGridStationSampler(lats, lons, stations)
                    print(f"[ECMWF 0.1°] Kirpilmis izgaralar hazir: {len(lats)}x{len(lons)}")

                # Yüzey orografisi (step 0) -> model rakımı (m)
                if step == 0:
                    z_sfc, _ = _get_field(fields, ["z", "orog"], level=0)
                    if z_sfc is not None:
                        model_elev_m = (sampler.sample(z_sfc) / 9.80665).astype(np.float32)

                # Temel yüzey alanları
                t2m_raw, _ = _get_field(fields, ["2t", "t2m"])
                td2m_raw, _ = _get_field(fields, ["2d", "d2m"])
                msl_raw, _ = _get_field(fields, ["msl", "prmsl"])
                u10_raw, _ = _get_field(fields, ["10u", "u10"])
                v10_raw, _ = _get_field(fields, ["10v", "v10"])
                tcc_raw, tcc_u = _get_field(fields, ["tcc"])
                gust_raw, _ = _get_field(fields, ["10fg", "fg10"])

                t2m_c = t2m_raw - 273.15
                td2m_c = td2m_raw - 273.15
                rh2m = compute_rh_percent(t2m_c, td2m_c)
                mslp_hpa = msl_raw / 100.0
                w10_kmh = np.hypot(u10_raw, v10_raw) * 3.6
                wdir10 = (np.rad2deg(np.arctan2(-u10_raw, -v10_raw)) + 360.0) % 360.0
                tcc_pct = tcc_raw * 100.0 if (tcc_u in ("(0 - 1)", "1") or float(np.nanmax(tcc_raw)) <= 1.05) else tcc_raw

                # Birikimli yağış (tp) -> mm (ECMWF ID 228 birimi m -> *1000)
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
                if step in MAP_STEPS:
                    tp_cum_cache[step] = tp_cum.copy()

                # Basınç seviyeleri
                t850_raw, _ = _get_field(fields, ["t"], level=850)
                t850_c = t850_raw - 273.15
                gh500_raw, _ = _get_field(fields, ["gh"], level=500)

                # İstasyonları örnekle (< 1 ms)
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

                # Harita çizimi (yalnızca MAP_STEPS adımlarında)
                if step in MAP_STEPS:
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

                    # Eski tp önbelleğini temizle (sadece son 24 saat yeterli)
                    for old_k in [k for k in tp_cum_cache if k < step - 24]:
                        del tp_cum_cache[old_k]

            print(f"[ECMWF 0.1°] Adim +{STATION_STEPS[batch_indices[-1]]:03d}h tamamlandi.")

        # 2. Haritaları R2'ye yükle
        print(f"[ECMWF 0.1°] {len(map_upload_queue)} harita dosyasi R2'ye yukleniyor...")
        upload_files_parallel(map_upload_queue, max_workers=12)

        # 3. 3.000 istasyon verisini (~123 il/ülke JSON grubu) R2'ye yükle
        print("[ECMWF 0.1°] TR ilceleri + EU sehirleri R2'ye yukleniyor...")
        station_meta = upload_station_outputs(
            model="ecmwf_01",
            run_iso=run_iso,
            run_id=run_id,
            steps_hours=STATION_STEPS,
            stations=stations,
            series_by_var=series_by_var,
            model_elev_m=model_elev_m,
            tmpdir=tmpdir,
        )

    # 4. Model Manifestini güncelle
    sorted_map_steps = sorted(MAP_STEPS)
    manifest = {
        "schemaVersion": "1.0",
        "model": "ecmwf_01",
        "label": "ECMWF IFS 0.1° (~9 km)",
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
        "pathTemplate": f"v1/maps/ecmwf_01/{run_id}/{{domain}}/{{layer}}_f{{step3}}.{{ext}}",
        "stations": {**station_meta, "stepsHours": STATION_STEPS},
        "attribution": "ECMWF Open Data (CC BY 4.0) & GeoNames (CC BY 4.0)",
    }
    upload_json("v1/manifests/ecmwf_01.json", manifest, max_age=300)
    print(f"[ECMWF 0.1°] TAMAMLANDI! ({station_meta['stationCount']} nokta, {station_meta['groupCount']} grup)")


if __name__ == "__main__":
    main()
