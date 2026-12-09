import os
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import eccodes
import numpy as np
import requests

from core.r2 import upload_files_parallel, upload_json
from core.render import IcosahedralRegridder, colorize_to_webp, export_isobars_geojson

BASE_URL = "https://opendata.dwd.de/weather/nwp/v1/m/icon-eu"

DOMAINS = {
    "tr": {"bbox": [25.0, 35.0, 46.0, 43.0], "width": 1050, "height": 520},
    "eu": {"bbox": [-12.0, 32.0, 48.0, 66.0], "width": 1200, "height": 960},
}

# 5 gün boyunca 6 saatlik adımlar (ileride ilk 72 saati 3 saatliğe genişletebilirsin)
STEPS_HOURS = [0, 6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72, 84, 96, 108, 120]

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Kriyomet-Pipeline/2.0 (CC-BY-4.0 DWD Open Data)"})


def _single_url(param: str, run_enc: str, hour: int) -> str:
    return f"{BASE_URL}/p/{param}/r/{run_enc}/s/PT{hour:03d}H00M.grib2"


def _pressure_url(param: str, pa: int, run_enc: str, hour: int) -> str:
    return f"{BASE_URL}/p/{param}/lvt1/100/lv1/{pa}/r/{run_enc}/s/PT{hour:03d}H00M.grib2"


def detect_latest_completed_run() -> tuple[str, str]:
    """En yeni tamamlanmış 00/06/12/18Z run'ını DWD dizin indeksinden otomatik bulur."""
    resp = SESSION.get(f"{BASE_URL}/p/T_2M/r/", timeout=30)
    resp.raise_for_status()

    matches = re.findall(r'(\d{4}-\d{2}-\d{2}T(?:00|06|12|18)(?::|%3A)00)/', resp.text)
    unique_runs = sorted({m.replace("%3A", ":") for m in matches}, reverse=True)

    for run_iso in unique_runs:
        run_enc = run_iso.replace(":", "%3A")
        check_url = _single_url("T_2M", run_enc, 120)
        head = SESSION.head(check_url, timeout=15)
        if head.status_code == 200:
            run_id = run_iso.replace("-", "").replace("T", "_").replace(":00", "z")
            return run_iso, run_id

    raise RuntimeError("Tamamlanmis (+120h) ICON-EU run'i bulunamadi.")


def fetch_grib_values(url: str) -> np.ndarray:
    """DWD v1 tek-mesajli CCSDS GRIB2 dosyasini dogrudan bellekten (RAM) cozer."""
    resp = SESSION.get(url, timeout=45)
    resp.raise_for_status()

    gid = eccodes.codes_new_from_message(resp.content)
    try:
        vals = eccodes.codes_get_values(gid).astype(np.float32)
        if eccodes.codes_get(gid, "bitmapPresent") == 1:
            missing = eccodes.codes_get(gid, "missingValue")
            vals[vals == missing] = np.nan
        return vals
    finally:
        eccodes.codes_release(gid)


def main():
    run_iso, run_id = detect_latest_completed_run()
    run_enc = run_iso.replace(":", "%3A")
    print(f"[ICON-EU] Secilen run: {run_iso}Z ({run_id})")

    # 1. Native icosahedral hücre merkezlerini indir (CLAT / CLON)
    clat = fetch_grib_values(_single_url("CLAT", run_enc, 0))
    clon = fetch_grib_values(_single_url("CLON", run_enc, 0))
    if np.nanmax(np.abs(clat)) <= 4.0:
        clat = np.rad2deg(clat)
        clon = np.rad2deg(clon)
    print(f"[ICON-EU] Grid yuklendi: {clat.size:,} hucre ({clat.min():.1f}..{clat.max():.1f}N)")

    # 2. Her domain için Web Mercator regridder'ı bir kez oluştur
    regridders = {
        name: IcosahedralRegridder(clat, clon, cfg["bbox"], cfg["width"], cfg["height"])
        for name, cfg in DOMAINS.items()
    }

    # 3. 24 saatlik yağış farkı için tüm TOT_PREC adımlarını önbelleğe al (0h = 0.0)
    tot_prec_cache: dict[int, np.ndarray] = {0: np.zeros_like(clat, dtype=np.float32)}
    prec_steps = [h for h in STEPS_HOURS if h > 0]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {h: pool.submit(fetch_grib_values, _single_url("TOT_PREC", run_enc, h)) for h in prec_steps}
        for h, fut in futs.items():
            tot_prec_cache[h] = fut.result()
    print(f"[ICON-EU] TOT_PREC ({len(prec_steps)} adim) indirildi.")

    # 4. Adım adım diğer alanları indir, çiz ve toplu R2 yüklemesine hazırla
    upload_queue: list[tuple[str, str, str, int]] = []
    available_layers = ["t850", "t2m", "mslp", "precip_24h"]

    with tempfile.TemporaryDirectory() as tmpdir:
        for h in STEPS_HOURS:
            with ThreadPoolExecutor(max_workers=3) as pool:
                f_t2m = pool.submit(fetch_grib_values, _single_url("T_2M", run_enc, h))
                f_pmsl = pool.submit(fetch_grib_values, _single_url("PMSL", run_enc, h))
                f_t850 = pool.submit(fetch_grib_values, _pressure_url("T", 85000, run_enc, h))

                t2m_c = f_t2m.result() - 273.15
                mslp_hpa = f_pmsl.result() / 100.0
                t850_c = f_t850.result() - 273.15

            precip_24h = None
            if h >= 24 and (h - 24) in tot_prec_cache:
                precip_24h = np.maximum(0.0, tot_prec_cache[h] - tot_prec_cache[h - 24])

            for dom_name, reg in regridders.items():
                prefix = f"v1/maps/icon_eu/{run_id}/{dom_name}"

                # 850 hPa Sıcaklık (WebP)
                p_t850 = os.path.join(tmpdir, f"{dom_name}_t850_f{h:03d}.webp")
                colorize_to_webp(reg.apply(t850_c), "t850", p_t850)
                upload_queue.append((p_t850, f"{prefix}/t850_f{h:03d}.webp", "image/webp", 21600))

                # 2m Sıcaklık (WebP)
                p_t2m = os.path.join(tmpdir, f"{dom_name}_t2m_f{h:03d}.webp")
                colorize_to_webp(reg.apply(t2m_c), "t2m", p_t2m)
                upload_queue.append((p_t2m, f"{prefix}/t2m_f{h:03d}.webp", "image/webp", 21600))

                # MSLP İzobar (GeoJSON)
                p_mslp = os.path.join(tmpdir, f"{dom_name}_mslp_f{h:03d}.geojson")
                export_isobars_geojson(reg.apply(mslp_hpa), reg.lons, reg.lats, p_mslp)
                upload_queue.append((p_mslp, f"{prefix}/mslp_f{h:03d}.geojson", "application/geo+json", 21600))

                # 24s Toplam Yağış (WebP — f024 ve sonrası)
                if precip_24h is not None:
                    p_prec = os.path.join(tmpdir, f"{dom_name}_precip_24h_f{h:03d}.webp")
                    colorize_to_webp(reg.apply(precip_24h), "precip_24h", p_prec)
                    upload_queue.append((p_prec, f"{prefix}/precip_24h_f{h:03d}.webp", "image/webp", 21600))

            print(f"[ICON-EU] +{h:03d}h cizildi.")

        print(f"[ICON-EU] R2'ye {len(upload_queue)} dosya yukleniyor...")
        upload_files_parallel(upload_queue, max_workers=10)

    # 5. Model Manifest JSON dosyasını güncelle (Web + Mobil ortak sözleşme)
    manifest = {
        "schemaVersion": "1.0",
        "model": "icon_eu",
        "label": "DWD ICON-EU (~6.5 km)",
        "runIso": f"{run_iso}:00Z",
        "runId": run_id,
        "updatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "domains": {
            k: {"bbox": v["bbox"], "crs": "EPSG:3857", "width": v["width"], "height": v["height"]}
            for k, v in DOMAINS.items()
        },
        "stepsHours": STEPS_HOURS,
        "layers": {
            "t850": {"format": "webp", "unit": "°C", "steps": STEPS_HOURS},
            "t2m": {"format": "webp", "unit": "°C", "steps": STEPS_HOURS},
            "mslp": {"format": "geojson", "unit": "hPa", "steps": STEPS_HOURS},
            "precip_24h": {"format": "webp", "unit": "mm", "steps": [h for h in STEPS_HOURS if h >= 24]},
        },
        "pathTemplate": f"v1/maps/icon_eu/{run_id}/{{domain}}/{{layer}}_f{{step3}}.{{ext}}",
        "attribution": "DWD Open Data (CC BY 4.0)",
    }
    upload_json("v1/manifests/icon_eu.json", manifest, max_age=300)
    print(f"[ICON-EU] TAMAMLANDI! Manifest guncellendi: v1/manifests/icon_eu.json ({run_id})")


if __name__ == "__main__":
    main()
