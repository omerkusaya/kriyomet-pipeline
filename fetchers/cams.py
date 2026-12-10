import json
import os
import tempfile
import zipfile
from collections import defaultdict
from datetime import datetime, timedelta, timezone

import cdsapi
import netCDF4
import numpy as np

from core.r2 import upload_files_parallel, upload_json
from core.stations import build_station_catalog

ADS_URL = "https://ads.atmosphere.copernicus.eu/api"
LEAD_HOURS = list(range(0, 97, 3))  # 0..96 saat, 3 saatlik = 33 adım

# Resmi EEA Avrupa Hava Kalitesi İndeksi (EAQI 0-100+) eşikleri
EAQI_BREAKPOINTS = {
    "pm25": [0, 10, 20, 25, 50, 75, 150],
    "pm10": [0, 20, 40, 50, 100, 150, 300],
    "no2":  [0, 40, 90, 120, 230, 340, 680],
    "o3":   [0, 50, 100, 130, 240, 380, 600],
    "so2":  [0, 100, 200, 350, 500, 750, 1250],
}
EAQI_SCORES = [0, 20, 40, 60, 80, 100, 150]


def _compute_eaqi(pm25: np.ndarray, pm10: np.ndarray, no2: np.ndarray, o3: np.ndarray, so2: np.ndarray) -> np.ndarray:
    mats = {"pm25": pm25, "pm10": pm10, "no2": no2, "o3": o3, "so2": so2}
    idx_out = np.full_like(pm10, np.nan, dtype=np.float32)
    for key, arr in mats.items():
        if arr is None:
            continue
        sub = np.interp(np.nan_to_num(arr, nan=-1.0), EAQI_BREAKPOINTS[key], EAQI_SCORES).astype(np.float32)
        sub[np.isnan(arr)] = np.nan
        idx_out = np.fmax(idx_out, sub)
    return idx_out


def _extract_nc(raw_path: str, tmpdir: str, tag: str) -> str:
    if zipfile.is_zipfile(raw_path):
        with zipfile.ZipFile(raw_path) as zf:
            nc_names = [n for n in zf.namelist() if n.endswith(".nc")]
            if not nc_names:
                raise RuntimeError(f"{tag} ZIP icinde .nc dosyasi bulunamadi.")
            sub_dir = os.path.join(tmpdir, tag)
            os.makedirs(sub_dir, exist_ok=True)
            return zf.extract(nc_names[0], sub_dir)
    return raw_path


def _download_cams_nc(client: cdsapi.Client, tmpdir: str) -> tuple[str, str]:
    now = datetime.now(timezone.utc)
    candidate_dates = [now.strftime("%Y-%m-%d"), (now - timedelta(days=1)).strftime("%Y-%m-%d")]

    last_err = None
    for date_str in candidate_dates:
        out_raw = os.path.join(tmpdir, f"cams_aq_{date_str}.dat")
        req = {
            "variable": [
                "dust",
                "particulate_matter_10um",
                "particulate_matter_2.5um",
                "nitrogen_dioxide",
                "ozone",
                "sulphur_dioxide",
            ],
            "model": ["ensemble"],
            "level": ["0"],
            "date": [f"{date_str}/{date_str}"],
            "type": ["forecast"],
            "time": ["00:00"],
            "leadtime_hour": [str(h) for h in LEAD_HOURS],
            "data_format": "netcdf_zip",
        }
        try:
            print(f"[CAMS] Avrupa hava kalitesi istegi ({date_str} 00Z)...", flush=True)
            client.retrieve("cams-europe-air-quality-forecasts", req, out_raw)
            return _extract_nc(out_raw, tmpdir, "aq"), f"{date_str}T00:00:00Z"
        except Exception as exc:
            print(f"[CAMS] {date_str} AQ denemesi basarisiz: {exc}", flush=True)
            last_err = exc

    raise RuntimeError(f"CAMS verisi alinamadi: {last_err}")


def _download_cams_uv_nc(client: cdsapi.Client, tmpdir: str, date_str: str) -> str | None:
    """CAMS Global (0.4°) uzerinden Avrupa+TR icin anlik uvbed (W/m²) ceker."""
    out_raw = os.path.join(tmpdir, f"cams_uv_{date_str}.dat")
    req = {
        "variable": ["uv_biologically_effective_dose"],
        "date": [f"{date_str}/{date_str}"],
        "time": ["00:00"],
        "leadtime_hour": [str(h) for h in LEAD_HOURS],
        "type": ["forecast"],
        "area": [67, -13, 31, 49],  # North, West, South, East
        "data_format": "netcdf_zip",
    }
    try:
        print(f"[CAMS] Global UV (uvbed) istegi ({date_str} 00Z)...", flush=True)
        client.retrieve("cams-global-atmospheric-composition-forecasts", req, out_raw)
        return _extract_nc(out_raw, tmpdir, "uv")
    except Exception as exc:
        print(f"[CAMS] Global UV atlandi (lisans/gecici hata): {exc}", flush=True)
        return None


def _find_var(ds: netCDF4.Dataset, hints: tuple[str, ...]) -> np.ndarray | None:
    for name in ds.variables:
        low = name.lower()
        if any(h in low for h in hints):
            arr = np.ma.filled(ds.variables[name][:], np.nan).astype(np.float32)
            # Olası (forecast_reference_time, forecast_period, lat, lon) veya (time, level, lat, lon) -> (time, lat, lon)
            while arr.ndim > 3:
                arr = arr[0] if arr.shape[0] == 1 else arr[:, 0]
            return arr
    return None


def _sample_grid_to_stations(
    nc_path: str,
    var_hints: dict[str, tuple[str, ...]],
    st_lats: np.ndarray,
    st_lons: np.ndarray,
) -> dict[str, np.ndarray]:
    with netCDF4.Dataset(nc_path, "r") as ds:
        lat_name = next(k for k in ds.variables if k.lower().startswith("lat"))
        lon_name = next(k for k in ds.variables if k.lower().startswith("lon"))
        lats = np.array(ds.variables[lat_name][:], dtype=np.float64)
        lons = np.array(ds.variables[lon_name][:], dtype=np.float64)

        lons = np.where(lons > 180.0, lons - 360.0, lons)
        lon_order = np.argsort(lons)
        lons_asc = lons[lon_order]

        flip_lat = lats[0] > lats[-1]
        lats_asc = lats[::-1] if flip_lat else lats

        in_bounds = (
            (st_lats >= lats_asc[0] - 0.5) & (st_lats <= lats_asc[-1] + 0.5)
            & (st_lons >= lons_asc[0] - 0.5) & (st_lons <= lons_asc[-1] + 0.5)
        )
        r_idx = np.clip(np.searchsorted(lats_asc, st_lats), 0, len(lats_asc) - 1)
        prev_r = np.maximum(r_idx - 1, 0)
        r_idx = np.where(np.abs(lats_asc[prev_r] - st_lats) < np.abs(lats_asc[r_idx] - st_lats), prev_r, r_idx)

        c_idx = np.clip(np.searchsorted(lons_asc, st_lons), 0, len(lons_asc) - 1)
        prev_c = np.maximum(c_idx - 1, 0)
        c_idx = np.where(np.abs(lons_asc[prev_c] - st_lons) < np.abs(lons_asc[c_idx] - st_lons), prev_c, c_idx)

        out: dict[str, np.ndarray] = {}
        for k, hints in var_hints.items():
            cube = _find_var(ds, hints)
            if cube is None:
                continue
            if flip_lat:
                cube = cube[:, ::-1, :]
            cube = cube[:, :, lon_order]
            mat = cube[:, r_idx, c_idx]
            mat[:, ~in_bounds] = np.nan
            out[k] = np.maximum(0.0, mat)
        return out


def main():
    stations = build_station_catalog()
    st_lats = np.array([s["lat"] for s in stations], dtype=np.float64)
    st_lons = np.array([s["lon"] for s in stations], dtype=np.float64)

    api_key = os.environ["CAMS_ADS_KEY"].strip()
    client = cdsapi.Client(url=ADS_URL, key=api_key, quiet=False)

    with tempfile.TemporaryDirectory() as tmpdir:
        aq_nc, run_iso = _download_cams_nc(client, tmpdir)
        date_str = run_iso[:10]
        run_id = date_str.replace("-", "") + "_00z"

        sampled = _sample_grid_to_stations(
            aq_nc,
            {
                "dust": ("dust",),
                "pm10": ("pm10",),
                "pm25": ("pm2p5", "pm2_5", "pm2.5"),
                "no2":  ("no2",),
                "o3":   ("o3", "go3", "ozone"),
                "so2":  ("so2",),
            },
            st_lats,
            st_lons,
        )
        n_steps = next(v.shape[0] for v in sampled.values())
        sampled["eaqi"] = _compute_eaqi(
            sampled.get("pm25"), sampled.get("pm10"), sampled.get("no2"), sampled.get("o3"), sampled.get("so2")
        )

        # CAMS Global UV (uvbed * 40 = WHO UV Index)
        has_uv = False
        uv_nc = _download_cams_uv_nc(client, tmpdir, date_str)
        if uv_nc:
            uv_res = _sample_grid_to_stations(uv_nc, {"uvbed": ("uvbed", "uv_biologically")}, st_lats, st_lons)
            if "uvbed" in uv_res:
                uv_mat = np.clip(uv_res["uvbed"] * 40.0, 0.0, 16.0)
                if uv_mat.shape[0] >= n_steps:
                    sampled["uv"] = uv_mat[:n_steps]
                    has_uv = True
                elif uv_mat.shape[0] > 0:
                    padded = np.full((n_steps, len(stations)), np.nan, dtype=np.float32)
                    padded[: uv_mat.shape[0]] = uv_mat
                    sampled["uv"] = padded
                    has_uv = True

        print(f"[CAMS] Islenen degiskenler: {sorted(sampled.keys())} | UV aktif: {has_uv}", flush=True)

        groups: dict[str, list[int]] = defaultdict(list)
        for i, s in enumerate(stations):
            groups[s["group"]].append(i)

        upload_queue: list[tuple[str, str, str, int]] = []
        steps_out = LEAD_HOURS[:n_steps]

        for gkey, idxs in groups.items():
            g_out = {}
            for i in idxs:
                sid = stations[i]["id"]
                st_obj = {}
                for k, mat in sampled.items():
                    if k == "uv":
                        st_obj[k] = [None if np.isnan(v) else round(float(v), 1) for v in mat[:, i]]
                    else:
                        st_obj[k] = [None if np.isnan(v) else int(round(float(v))) for v in mat[:, i]]
                g_out[sid] = st_obj

            payload = {
                "schemaVersion": "1.0",
                "model": "cams_eu",
                "runIso": run_iso,
                "runId": run_id,
                "stepsHours": steps_out,
                "units": {
                    "eaqi": "index",
                    "uv": "index",
                    "dust": "µg/m³",
                    "pm10": "µg/m³",
                    "pm25": "µg/m³",
                    "no2": "µg/m³",
                    "o3": "µg/m³",
                    "so2": "µg/m³",
                },
                "stations": g_out,
            }
            lp = os.path.join(tmpdir, gkey.replace("/", "_") + ".json")
            with open(lp, "w", encoding="utf-8") as f:
                json.dump(payload, f, separators=(",", ":"))
            upload_queue.append((lp, f"v1/airquality/{gkey}.json", "application/json", 21600))

        upload_files_parallel(upload_queue, max_workers=12)

    manifest = {
        "schemaVersion": "1.0",
        "model": "cams_eu",
        "label": "Copernicus CAMS Avrupa Hava Kalitesi (0.1°) & UV",
        "runIso": run_iso,
        "runId": run_id,
        "updatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "stepsHours": steps_out,
        "hasUv": has_uv,
        "pathTemplate": "v1/airquality/{group}.json",
        "groupCount": len(groups),
        "attribution": "Copernicus Atmosphere Monitoring Service (CAMS, CC BY 4.0)",
    }
    upload_json("v1/manifests/cams.json", manifest, max_age=600)
    print(f"[CAMS] TAMAMLANDI! ({run_id}, {len(groups)} grup, {n_steps} adim, UV={has_uv})", flush=True)


if __name__ == "__main__":
    main()
