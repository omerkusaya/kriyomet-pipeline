import io
import json
import os
import re
import unicodedata
import zipfile
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import requests
from scipy.spatial import cKDTree

from core.r2 import upload_files_parallel, upload_json

GEONAMES_TR_URL = "https://download.geonames.org/export/dump/TR.zip"
GEONAMES_CITIES_URL = "https://download.geonames.org/export/dump/cities15000.zip"
GEONAMES_ADMIN1_URL = "https://download.geonames.org/export/dump/admin1CodesASCII.txt"
R2_PUBLIC_BASE = os.environ.get("R2_PUBLIC_URL", "https://pub-ac6e8578a37544c58b85caf95c2f568a.r2.dev").rstrip("/")

STATION_VAR_NAMES = [
    "t2m", "td2m", "rh2m", "mslp", "precip", "w10", "wdir10", "gust10", "tcc", "swrad", "cape",
    "t925", "t850", "t700", "t500", "t300",
    "gh925", "gh850", "gh700", "gh500", "gh300",
    "rh925", "rh850", "rh700", "rh500", "rh300",
    "w925", "wd925", "w850", "wd850", "w700", "wd700", "w500", "wd500", "w300", "wd300",
]

# Run karşılaştırma (00Z vs 06Z vs 12Z) için hafif 3 saatlik arşiv değişkenleri
HISTORY_VARS = (
    "t2m", "td2m", "rh2m", "precip", "w10", "swrad",
    "t925", "t850", "t700", "t500", "gh925", "gh850", "gh700", "gh500",
)

STATION_UNITS = {
    "t2m": "°C", "td2m": "°C", "rh2m": "%", "mslp": "hPa",
    "precip": "mm", "w10": "km/sa", "wdir10": "deg", "gust10": "km/sa",
    "tcc": "%", "swrad": "W/m²", "cape": "J/kg",
    "t925": "°C", "t850": "°C", "t700": "°C", "t500": "°C", "t300": "°C",
    "gh925": "m", "gh850": "m", "gh700": "m", "gh500": "m", "gh300": "m",
    "rh925": "%", "rh850": "%", "rh700": "%", "rh500": "%", "rh300": "%",
    "w925": "km/sa", "wd925": "deg", "w850": "km/sa", "wd850": "deg",
    "w700": "km/sa", "wd700": "deg", "w500": "km/sa", "wd500": "deg",
    "w300": "km/sa", "wd300": "deg",
}

EU_COUNTRIES = {
    "AL", "AD", "AT", "BA", "BE", "BG", "BY", "CH", "CY", "CZ", "DE", "DK",
    "EE", "ES", "FI", "FR", "GB", "GE", "GR", "HR", "HU", "IE", "IT", "LT",
    "LU", "LV", "MD", "ME", "MK", "MT", "NL", "NO", "PL", "PT", "RO", "RS",
    "RU", "SE", "SI", "SK", "UA", "XK", "AM", "AZ",
}

TR_MOUNTAINS = [
    {"id": "tr-mtn-uludag", "name": "Uludağ (Oteller)", "parent": "Bursa", "cc": "TR", "lat": 40.106, "lon": 29.131, "elev": 1865, "group": "tr/bursa", "kind": "mountain"},
    {"id": "tr-mtn-kartepe", "name": "Kartepe Kayak Merkezi", "parent": "Kocaeli", "cc": "TR", "lat": 40.654, "lon": 30.106, "elev": 1606, "group": "tr/kocaeli", "kind": "mountain"},
    {"id": "tr-mtn-kartalkaya", "name": "Kartalkaya", "parent": "Bolu", "cc": "TR", "lat": 40.588, "lon": 31.805, "elev": 2000, "group": "tr/bolu", "kind": "mountain"},
    {"id": "tr-mtn-ilgaz", "name": "Ilgaz Dağı", "parent": "Kastamonu", "cc": "TR", "lat": 41.073, "lon": 33.733, "elev": 1850, "group": "tr/kastamonu", "kind": "mountain"},
    {"id": "tr-mtn-erciyes", "name": "Erciyes Kayak Merkezi", "parent": "Kayseri", "cc": "TR", "lat": 38.544, "lon": 35.527, "elev": 2200, "group": "tr/kayseri", "kind": "mountain"},
    {"id": "tr-mtn-palandoken", "name": "Palandöken", "parent": "Erzurum", "cc": "TR", "lat": 39.852, "lon": 41.281, "elev": 2200, "group": "tr/erzurum", "kind": "mountain"},
    {"id": "tr-mtn-sarikamis", "name": "Sarıkamış Cıbıltepe", "parent": "Kars", "cc": "TR", "lat": 40.305, "lon": 42.592, "elev": 2200, "group": "tr/kars", "kind": "mountain"},
    {"id": "tr-mtn-davraz", "name": "Davraz Kayak Merkezi", "parent": "Isparta", "cc": "TR", "lat": 37.783, "lon": 30.758, "elev": 1650, "group": "tr/isparta", "kind": "mountain"},
    {"id": "tr-mtn-saklikent", "name": "Saklıkent Kayak Merkezi", "parent": "Antalya", "cc": "TR", "lat": 36.842, "lon": 30.335, "elev": 1850, "group": "tr/antalya", "kind": "mountain"},
    {"id": "tr-mtn-yildizdagi", "name": "Yıldız Dağı", "parent": "Sivas", "cc": "TR", "lat": 40.135, "lon": 36.935, "elev": 1650, "group": "tr/sivas", "kind": "mountain"},
    {"id": "tr-mtn-zigana", "name": "Zigana Geçidi", "parent": "Gümüşhane", "cc": "TR", "lat": 40.642, "lon": 39.403, "elev": 2032, "group": "tr/gumushane", "kind": "mountain"},
    {"id": "tr-mtn-ovit", "name": "Ovit Geçidi", "parent": "Rize", "cc": "TR", "lat": 40.625, "lon": 40.785, "elev": 2640, "group": "tr/rize", "kind": "mountain"},
    {"id": "tr-mtn-bozdag", "name": "Bozdağ Kayak Merkezi", "parent": "İzmir", "cc": "TR", "lat": 38.332, "lon": 28.111, "elev": 1528, "group": "tr/izmir", "kind": "mountain"},
    {"id": "tr-mtn-elmali", "name": "Elmadağ Kayak Merkezi", "parent": "Ankara", "cc": "TR", "lat": 39.805, "lon": 32.993, "elev": 1580, "group": "tr/ankara", "kind": "mountain"},
    {"id": "tr-mtn-nemrut", "name": "Nemrut Krateri", "parent": "Bitlis", "cc": "TR", "lat": 38.618, "lon": 42.232, "elev": 2250, "group": "tr/bitlis", "kind": "mountain"},
]

_TR_TRANS = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def slugify(text: str) -> str:
    s = text.translate(_TR_TRANS)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii").lower()
    s = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    return s or "unknown"

def _parse_int(val: str, fallback: int = 0) -> int:
    try:
        return int(val)
    except (ValueError, TypeError):
        return fallback


def _parse_elev(elev_str: str, dem_str: str) -> int:
    for raw in (elev_str, dem_str):
        try:
            v = int(raw)
            if v > -500:
                return max(0, v)
        except (ValueError, TypeError):
            continue
    return 0


def build_station_catalog(eu_bbox: tuple[float, float, float, float] = (-12.0, 32.0, 48.0, 66.0)) -> list[dict]:
    sess = requests.Session()
    sess.headers.update({"User-Agent": "Kriyomet-Pipeline/2.4"})

    r_adm1 = sess.get(GEONAMES_ADMIN1_URL, timeout=60)
    r_adm1.raise_for_status()
    admin1_map: dict[str, str] = {}
    for line in r_adm1.text.splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            name = re.sub(r"\s+Province$", "", parts[1]).strip()
            admin1_map[parts[0]] = name

    stations: list[dict] = []
    seen_ids: set[str] = set()

    # 1) Türkiye: Önce tüm yerleşim merkezlerini (PPLC/PPLA/PPLA2/PPL) indeksle,
    #    sonra ADM2 ilçe kayıtlarını kendi gerçek yerleşim merkezi koordinat & rakımına bağla.
    r_tr = sess.get(GEONAMES_TR_URL, timeout=90)
    r_tr.raise_for_status()
    adm2_rows: list[list[str]] = []
    ppl_by_adm2: dict[tuple[str, str], list[dict]] = defaultdict(list)
    ppl_by_name: dict[tuple[str, str], list[dict]] = defaultdict(list)

    seat_rank = {"PPLC": 4, "PPLA": 3, "PPLA2": 3, "PPLA3": 2, "PPL": 1}

    with zipfile.ZipFile(io.BytesIO(r_tr.content)) as zf:
        with zf.open("TR.txt") as f:
            for raw_line in f:
                cols = raw_line.decode("utf-8", errors="ignore").rstrip("\n").split("\t")
                if len(cols) < 17:
                    continue
                fclass, fcode = cols[6], cols[7]
                if fcode == "ADM2":
                    adm2_rows.append(cols)
                elif fclass == "P" and fcode in seat_rank:
                    rec = {
                        "slug": slugify(cols[1]),
                        "rank": seat_rank[fcode],
                        "pop": _parse_int(cols[14], 0),
                        "lat": float(cols[4]),
                        "lon": float(cols[5]),
                        "elev": _parse_elev(cols[15], cols[16]),
                    }
                    adm1, adm2 = cols[10], cols[11]
                    if adm2:
                        ppl_by_adm2[(adm1, adm2)].append(rec)
                    ppl_by_name[(adm1, rec["slug"])].append(rec)

    for cols in adm2_rows:
        gid = f"tr-{cols[0]}"
        if gid in seen_ids:
            continue
        seen_ids.add(gid)

        raw_name = re.sub(r"\s+(İlçesi|Ilcesi|District)$", "", cols[1], flags=re.I).strip()
        name_slug = slugify(raw_name)
        adm1, adm2 = cols[10], cols[11]
        prov = admin1_map.get(f"TR.{adm1}", "Türkiye")

        lat = float(cols[4])
        lon = float(cols[5])
        elev = _parse_elev(cols[15], cols[16])

        # Gerçek ilçe merkezini seç (ilçe sınırı içindeki ana yerleşim; 60 km güvenlik filtresiyle)
        cands = ppl_by_adm2.get((adm1, adm2), []) or ppl_by_name.get((adm1, name_slug), [])
        nearby = [c for c in cands if abs(c["lat"] - lat) < 0.6 and abs(c["lon"] - lon) < 0.7]
        if nearby:
            best = max(
                nearby,
                key=lambda c: (1 if c["slug"] == name_slug else 0, c["rank"], c["pop"]),
            )
            lat, lon, elev = best["lat"], best["lon"], best["elev"]

        stations.append(
            {
                "id": gid,
                "name": raw_name,
                "parent": prov,
                "cc": "TR",
                "lat": round(lat, 4),
                "lon": round(lon, 4),
                "elev": elev,
                "group": f"tr/{slugify(prov)}",
                "kind": "district",
            }
        )

    for m in TR_MOUNTAINS:
        stations.append(m)

    west, south, east, north = eu_bbox
    r_eu = sess.get(GEONAMES_CITIES_URL, timeout=90)
    r_eu.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r_eu.content)) as zf:
        with zf.open("cities15000.txt") as f:
            for raw_line in f:
                cols = raw_line.decode("utf-8", errors="ignore").rstrip("\n").split("\t")
                if len(cols) < 17:
                    continue
                cc = cols[8]
                if cc not in EU_COUNTRIES or cc == "TR":
                    continue
                lat = float(cols[4])
                lon = float(cols[5])
                if not (south <= lat <= north and west <= lon <= east):
                    continue
                pop = _parse_int(cols[14], 0)
                fcode = cols[7]
                if pop < 30000 and fcode != "PPLC":
                    continue

                gid = f"eu-{cols[0]}"
                if gid in seen_ids:
                    continue
                seen_ids.add(gid)

                region = admin1_map.get(f"{cc}.{cols[10]}", cc)
                elev = _parse_elev(cols[15], cols[16])
                stations.append(
                    {
                        "id": gid,
                        "name": cols[1].strip(),
                        "parent": region,
                        "cc": cc,
                        "lat": round(lat, 4),
                        "lon": round(lon, 4),
                        "elev": elev,
                        "group": f"eu/{cc.lower()}",
                        "kind": "capital" if fcode == "PPLC" else "city",
                    }
                )

    stations.sort(key=lambda x: (0 if x["cc"] == "TR" else 1, x["group"], x["name"]))
    return stations

class RegularGridStationSampler:
    def __init__(self, lats_asc: np.ndarray, lons_asc: np.ndarray, stations: list[dict]):
        st_lats = np.array([s["lat"] for s in stations], dtype=np.float64)
        st_lons = np.array([s["lon"] for s in stations], dtype=np.float64)

        self.row_idx = np.clip(np.searchsorted(lats_asc, st_lats), 0, len(lats_asc) - 1)
        prev_r = np.maximum(self.row_idx - 1, 0)
        use_prev_r = np.abs(lats_asc[prev_r] - st_lats) < np.abs(lats_asc[self.row_idx] - st_lats)
        self.row_idx = np.where(use_prev_r, prev_r, self.row_idx)

        self.col_idx = np.clip(np.searchsorted(lons_asc, st_lons), 0, len(lons_asc) - 1)
        prev_c = np.maximum(self.col_idx - 1, 0)
        use_prev_c = np.abs(lons_asc[prev_c] - st_lons) < np.abs(lons_asc[self.col_idx] - st_lons)
        self.col_idx = np.where(use_prev_c, prev_c, self.col_idx)

    def sample(self, grid_2d: np.ndarray) -> np.ndarray:
        return grid_2d[self.row_idx, self.col_idx]


class IcosahedralStationSampler:
    def __init__(self, clat: np.ndarray, clon: np.ndarray, stations: list[dict]):
        def _xyz(lat_d, lon_d):
            la, lo = np.deg2rad(lat_d), np.deg2rad(lon_d)
            c = np.cos(la)
            return np.column_stack((c * np.cos(lo), c * np.sin(lo), np.sin(la)))

        st_lats = np.array([s["lat"] for s in stations], dtype=np.float64)
        st_lons = np.array([s["lon"] for s in stations], dtype=np.float64)

        mask = (clat >= 28.0) & (clat <= 70.0) & (clon >= -16.0) & (clon <= 52.0)
        self.src_idx = np.nonzero(mask)[0]

        tree = cKDTree(_xyz(clat[self.src_idx], clon[self.src_idx]))
        dists, nn = tree.query(_xyz(st_lats, st_lons), k=4, workers=-1)
        weights = 1.0 / np.maximum(dists, 1e-7) ** 2
        weights /= weights.sum(axis=1, keepdims=True)

        self.nn = nn.astype(np.int32)
        self.weights = weights.astype(np.float32)

    def sample(self, raw_values: np.ndarray) -> np.ndarray:
        sub = raw_values[self.src_idx]
        return np.sum(sub[self.nn] * self.weights, axis=1)


def _merge_recent_runs(model: str, run_id: str, run_iso: str, hist_steps: list[int], max_keep: int = 4) -> list[dict]:
    """R2'deki önceki manifestten recentRuns geçmişini okuyup yeni run'ı başa ekler."""
    prev_runs: list[dict] = []
    try:
        resp = requests.get(f"{R2_PUBLIC_BASE}/v1/manifests/{model}.json", timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            prev_runs = data.get("stations", {}).get("recentRuns", []) or []
    except Exception:
        prev_runs = []

    current = {"runId": run_id, "runIso": run_iso, "stepsHours": hist_steps}
    merged = [current] + [r for r in prev_runs if isinstance(r, dict) and r.get("runId") != run_id]
    merged.sort(key=lambda r: r.get("runIso", ""), reverse=True)
    return merged[:max_keep]


def upload_station_outputs(
    model: str,
    run_iso: str,
    run_id: str,
    steps_hours: list[int],
    stations: list[dict],
    series_by_var: dict[str, np.ndarray],
    model_elev_m: np.ndarray,
    tmpdir: str,
) -> dict:
    catalog_payload = {
        "schemaVersion": "1.0",
        "updatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "attribution": "GeoNames (CC BY 4.0)",
        "count": len(stations),
        "stations": [
            [s["id"], s["name"], s["parent"], s["cc"], s["lat"], s["lon"], s["elev"], s["group"], s["kind"]]
            for s in stations
        ],
        "fields": ["id", "name", "parent", "cc", "lat", "lon", "elev", "group", "kind"],
    }
    upload_json("v1/stations/catalog.json", catalog_payload, max_age=86400)

    groups: dict[str, list[int]] = defaultdict(list)
    for idx, st in enumerate(stations):
        groups[st["group"]].append(idx)

    upload_queue: list[tuple[str, str, str, int]] = []
    round_1 = {"t2m", "td2m", "mslp", "precip", "w10", "gust10", "t925", "t850", "t700", "t500", "t300"}
    round_0 = {
        "rh2m", "wdir10", "tcc", "swrad", "cape",
        "gh925", "gh850", "gh700", "gh500", "gh300",
        "rh925", "rh850", "rh700", "rh500", "rh300",
        "w925", "wd925", "w850", "wd850", "w700", "wd700", "w500", "wd500", "w300", "wd300",
    }

    # 3 saatlik hafif run arşivi için indeksler ve yağış kütle toplama haritası
    hist_indices = [i for i, h in enumerate(steps_hours) if h % 3 == 0]
    hist_steps = [steps_hours[i] for i in hist_indices]

    def _fmt(arr: np.ndarray, var_name: str) -> list:
        if var_name in round_0:
            return [None if np.isnan(v) else int(round(float(v))) for v in arr]
        if var_name in round_1:
            return [None if np.isnan(v) else round(float(v), 1) for v in arr]
        return [None if np.isnan(v) else round(float(v), 2) for v in arr]

    for group_key, indices in groups.items():
        group_stations = {}
        hist_stations = {}

        for idx in indices:
            st = stations[idx]
            vars_out = {}
            hist_vars_out = {}

            for var_name, mat in series_by_var.items():
                col = mat[:, idx]
                vars_out[var_name] = _fmt(col, var_name)

                if var_name in HISTORY_VARS:
                    if var_name == "precip":
                        agg = []
                        for k, hi in enumerate(hist_indices):
                            if k == 0:
                                agg.append(0.0)
                            else:
                                sl = col[hist_indices[k - 1] + 1 : hi + 1]
                                agg.append(None if np.all(np.isnan(sl)) else round(float(np.nansum(sl)), 1))
                        hist_vars_out[var_name] = agg
                    else:
                        hist_vars_out[var_name] = _fmt(col[hist_indices], var_name)

            m_elev = None if np.isnan(model_elev_m[idx]) else int(round(float(model_elev_m[idx])))
            base_st = {
                "name": st["name"],
                "lat": st["lat"],
                "lon": st["lon"],
                "elev": st["elev"],
                "modelElev": m_elev,
            }
            group_stations[st["id"]] = {**base_st, "vars": vars_out}
            hist_stations[st["id"]] = {**base_st, "vars": hist_vars_out}

        safe_fname = group_key.replace("/", "_") + ".json"

        # 1) Güncel tam veri (36 değişken, tam saatlik)
        payload = {
            "schemaVersion": "1.1",
            "model": model,
            "runIso": run_iso,
            "runId": run_id,
            "stepsHours": steps_hours,
            "units": {k: STATION_UNITS.get(k, "") for k in series_by_var.keys()},
            "stations": group_stations,
        }
        local_path = os.path.join(tmpdir, safe_fname)
        with open(local_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))
        upload_queue.append((local_path, f"v1/stations/{model}/{group_key}.json", "application/json", 14400))

        # 2) Run karşılaştırma arşivi (14 temel değişken, 3 saatlik, 2 gün sonra R2 Lifecycle temizler)
        hist_payload = {
            "schemaVersion": "1.1",
            "model": model,
            "runIso": run_iso,
            "runId": run_id,
            "stepsHours": hist_steps,
            "stations": hist_stations,
        }
        hist_local = os.path.join(tmpdir, f"hist_{safe_fname}")
        with open(hist_local, "w", encoding="utf-8") as f:
            json.dump(hist_payload, f, separators=(",", ":"))
        upload_queue.append(
            (hist_local, f"v1/stations_runs/{model}/{run_id}/{group_key}.json", "application/json", 86400)
        )

    upload_files_parallel(upload_queue, max_workers=12)
    recent_runs = _merge_recent_runs(model, run_id, run_iso, hist_steps, max_keep=4)
    return {
        "stationCount": len(stations),
        "groupCount": len(groups),
        "pathTemplate": f"v1/stations/{model}/{{group}}.json",
        "runPathTemplate": f"v1/stations_runs/{model}/{{runId}}/{{group}}.json",
        "recentRuns": recent_runs,
    }
