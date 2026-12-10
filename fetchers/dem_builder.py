import gzip
import io
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import boto3
import numpy as np
import requests
import tifffile

from core.r2 import upload_json
from core.stations import build_station_catalog

COP_DEM_BASE = "https://copernicus-dem-90m.s3.amazonaws.com"
TR_BBOX = (25, 35, 46, 43)  # west, south, east, north (tam derece)
EU_BBOX = (-12, 32, 48, 66)
TR_SUB_SIZE = 600  # 0.5° x 0.5° -> doğal 90 m
EU_TILE_SIZE = 360  # 1.0° x 1.0° -> ~300 m

_THREAD_LOCAL = threading.local()


def _get_session() -> requests.Session:
    if not hasattr(_THREAD_LOCAL, "session"):
        s = requests.Session()
        s.headers.update({"User-Agent": "Kriyomet-DEM-Builder/1.0"})
        _THREAD_LOCAL.session = s
    return _THREAD_LOCAL.session


def _get_s3():
    if not hasattr(_THREAD_LOCAL, "s3"):
        account_id = os.environ["R2_ACCOUNT_ID"]
        _THREAD_LOCAL.s3 = boto3.client(
            "s3",
            endpoint_url=f"https://{account_id}.r2.cloudflarestorage.com",
            aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
            aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
            region_name="auto",
        )
    return _THREAD_LOCAL.s3


def _copernicus_url(lat0: int, lon0: int) -> str:
    ns = "N" if lat0 >= 0 else "S"
    ew = "E" if lon0 >= 0 else "W"
    name = f"Copernicus_DSM_COG_30_{ns}{abs(lat0):02d}_00_{ew}{abs(lon0):03d}_00_DEM"
    return f"{COP_DEM_BASE}/{name}/{name}.tif"


def _resample_2d(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    h, w = arr.shape
    if h == out_h and w == out_w:
        return arr
    r_idx = np.clip(np.round(np.linspace(0, h - 1, out_h)).astype(np.int32), 0, h - 1)
    c_idx = np.clip(np.round(np.linspace(0, w - 1, out_w)).astype(np.int32), 0, w - 1)
    return arr[r_idx[:, None], c_idx[None, :]]


def _upload_gz_bin(bucket: str, key: str, arr_i16: np.ndarray) -> int:
    raw = np.ascontiguousarray(arr_i16, dtype="<i2").tobytes()
    gz = gzip.compress(raw, compresslevel=6)
    _get_s3().put_object(
        Bucket=bucket,
        Key=key,
        Body=gz,
        ContentType="application/octet-stream",
        ContentEncoding="gzip",
        CacheControl="public, max-age=31536000, immutable",
    )
    return len(gz)


def _fetch_tif(lat0: int, lon0: int) -> np.ndarray | None:
    url = _copernicus_url(lat0, lon0)
    sess = _get_session()
    for attempt in range(3):
        try:
            r = sess.get(url, timeout=45)
            if r.status_code == 404:
                return None  # Saf deniz karosu
            if r.status_code == 200:
                arr = tifffile.imread(io.BytesIO(r.content)).astype(np.float32)
                arr = np.where(np.isnan(arr) | (arr < -500.0) | (arr > 9000.0), 0.0, arr)
                return arr
            time.sleep(1.5 * (attempt + 1))
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return None


def _process_one(lat0: int, lon0: int, is_tr: bool, bucket: str) -> tuple[list[str], int]:
    arr = _fetch_tif(lat0, lon0)
    if arr is None:
        return [], 0

    uploaded_keys: list[str] = []
    total_bytes = 0
    h, w = arr.shape

    if is_tr:
        mid_r, mid_c = h // 2, w // 2
        # Row 0 = Kuzey (lat0 + 1), Row h-1 = Güney (lat0)
        quads = [
            (lat0 * 2 + 1, lon0 * 2,     arr[:mid_r, :mid_c]),  # KB (North-West)
            (lat0 * 2 + 1, lon0 * 2 + 1, arr[:mid_r, mid_c:]),  # KD (North-East)
            (lat0 * 2,     lon0 * 2,     arr[mid_r:, :mid_c]),  # GB (South-West)
            (lat0 * 2,     lon0 * 2 + 1, arr[mid_r:, mid_c:]),  # GD (South-East)
        ]
        for lh, loh, sub in quads:
            if float(np.max(np.abs(sub))) < 0.5:
                continue  # Saf deniz alt-karosu -> atla (frontend 0 m kabul eder)
            grid = np.rint(_resample_2d(sub, TR_SUB_SIZE, TR_SUB_SIZE)).astype(np.int16)
            tkey = f"tr_{lh}_{loh}"
            total_bytes += _upload_gz_bin(bucket, f"v1/dem/{tkey}.bin", grid)
            uploaded_keys.append(tkey)
    else:
        if float(np.max(np.abs(arr))) < 0.5:
            return [], 0
        grid = np.rint(_resample_2d(arr, EU_TILE_SIZE, EU_TILE_SIZE)).astype(np.int16)
        tkey = f"eu_{lat0}_{lon0}"
        total_bytes += _upload_gz_bin(bucket, f"v1/dem/{tkey}.bin", grid)
        uploaded_keys.append(tkey)

    return uploaded_keys, total_bytes


def main():
    bucket = os.environ["R2_BUCKET"]
    stations = build_station_catalog()

    tr_w, tr_s, tr_e, tr_n = TR_BBOX
    eu_w, eu_s, eu_e, eu_n = EU_BBOX

    tr_tiles: set[tuple[int, int]] = set()
    for lat0 in range(tr_s, tr_n):
        for lon0 in range(tr_w, tr_e):
            tr_tiles.add((lat0, lon0))

    # Avrupa: katalogdaki istasyonların 1° tamponlu tüm 1°x1° kara kareleri
    eu_tiles: set[tuple[int, int]] = set()
    for st in stations:
        blat = int(np.floor(st["lat"]))
        blon = int(np.floor(st["lon"]))
        for dlat in (-1, 0, 1):
            for dlon in (-1, 0, 1):
                la, lo = blat + dlat, blon + dlon
                if eu_s <= la < eu_n and eu_w <= lo < eu_e and (la, lo) not in tr_tiles:
                    eu_tiles.add((la, lo))

    jobs = [(la, lo, True) for la, lo in sorted(tr_tiles)] + [(la, lo, False) for la, lo in sorted(eu_tiles)]
    print(f"[DEM] Aday 1° karo sayisi: TR={len(tr_tiles)}, EU={len(eu_tiles)} (Toplam {len(jobs)})", flush=True)

    tr_keys: list[str] = []
    eu_keys: list[str] = []
    total_bytes = 0
    done = 0

    with ThreadPoolExecutor(max_workers=10) as pool:
        futs = [(is_tr, pool.submit(_process_one, la, lo, is_tr, bucket)) for la, lo, is_tr in jobs]
        for is_tr, fut in futs:
            keys, nbytes = fut.result()
            if is_tr:
                tr_keys.extend(keys)
            else:
                eu_keys.extend(keys)
            total_bytes += nbytes
            done += 1
            if done % 80 == 0 or done == len(jobs):
                print(f"[DEM] Ilerleme: {done}/{len(jobs)} | Yuklenen: TR={len(tr_keys)}, EU={len(eu_keys)} ({total_bytes / 1e6:.1f} MB)", flush=True)

    manifest = {
        "schemaVersion": "1.0",
        "source": "Copernicus DEM GLO-90 (AWS Open Data)",
        "updatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dtype": "int16_le",
        "rowOrder": "north_to_south",
        "tr": {
            "bbox": list(TR_BBOX),
            "tileStepDeg": 0.5,
            "gridSize": TR_SUB_SIZE,
            "keyFormat": "tr_{floor(lat*2)}_{floor(lon*2)}",
            "tiles": sorted(tr_keys),
        },
        "eu": {
            "bbox": list(EU_BBOX),
            "tileStepDeg": 1.0,
            "gridSize": EU_TILE_SIZE,
            "keyFormat": "eu_{floor(lat)}_{floor(lon)}",
            "tiles": sorted(eu_keys),
        },
        "pathTemplate": "v1/dem/{tileKey}.bin",
        "totalSizeMB": round(total_bytes / 1e6, 2),
        "attribution": "© DLR e.V. 2010–2014 / Airbus Defence and Space (Copernicus DEM GLO-90)",
    }
    upload_json("v1/manifests/dem.json", manifest, max_age=86400)
    print(f"[DEM] TAMAMLANDI! TR={len(tr_keys)} (90m), EU={len(eu_keys)} (~300m) | Toplam {total_bytes / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
