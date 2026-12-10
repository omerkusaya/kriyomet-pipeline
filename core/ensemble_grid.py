import json
import os
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

from core.r2 import upload_files_parallel, upload_json
from core.stations import build_station_catalog

TR_BBOX = (25.0, 35.0, 46.0, 43.0)
EU_BBOX = (-12.0, 32.0, 48.0, 66.0)


def build_ensemble_tile_plan(grid_step_tr: float = 0.25, grid_step_eu: float = 0.50) -> list[dict]:
    """
    Türkiye için 1°x1° (0.25° ızgara), Avrupa için yalnızca yerleşim barındıran
    3°x3° (0.50° ızgara) coğrafi kutu planı çıkarır.
    """
    stations = build_station_catalog()
    tr_boxes: set[tuple[int, int]] = set()
    eu_boxes: set[tuple[int, int]] = set()

    w_tr, s_tr, e_tr, n_tr = TR_BBOX
    for st in stations:
        lat, lon = st["lat"], st["lon"]
        if s_tr <= lat <= n_tr and w_tr <= lon <= e_tr:
            tr_boxes.add((int(np.floor(lat)), int(np.floor(lon))))
        else:
            b_lat = int(np.floor(lat / 3.0) * 3)
            b_lon = int(np.floor(lon / 3.0) * 3)
            eu_boxes.add((b_lat, b_lon))

    tiles: list[dict] = []

    for lat0, lon0 in sorted(tr_boxes):
        lats = [round(lat0 + i * grid_step_tr, 2) for i in range(int(round(1.0 / grid_step_tr)) + 1)]
        lons = [round(lon0 + j * grid_step_tr, 2) for j in range(int(round(1.0 / grid_step_tr)) + 1)]
        tiles.append({"key": f"tr_{lat0}_{lon0}", "scope": "tr", "lat0": lat0, "lon0": lon0, "step": grid_step_tr, "lats": lats, "lons": lons})

    for lat0, lon0 in sorted(eu_boxes):
        lats = [round(lat0 + i * grid_step_eu, 2) for i in range(int(round(3.0 / grid_step_eu)) + 1)]
        lons = [round(lon0 + j * grid_step_eu, 2) for j in range(int(round(3.0 / grid_step_eu)) + 1)]
        tiles.append({"key": f"eu_{lat0}_{lon0}", "scope": "eu", "lat0": lat0, "lon0": lon0, "step": grid_step_eu, "lats": lats, "lons": lons})

    return tiles


def upload_ensemble_tiles(
    model_key: str,
    label: str,
    run_iso: str,
    run_id: str,
    steps_hours: list[int],
    member_ids: list[str],
    lats_src: np.ndarray,
    lons_src: np.ndarray,
    data_by_var: dict[str, np.ndarray],
    tiles: list[dict],
    tmpdir: str,
    attribution: str,
) -> dict:
    """
    data_by_var[var] şekli: (n_steps, n_members, n_lat, n_lon) float32
    Değerler dosya boyutunu küçültmek için 10x tam sayı (tamsayı ölçek = 10) olarak yazılır.
    """
    scales = {"t2m": 10, "t850": 10, "mslp": 10, "w10": 10, "precip": 10, "snow": 10}
    upload_queue: list[tuple[str, str, str, int]] = []

    def _nearest_idx(arr: np.ndarray, targets: list[float]) -> np.ndarray:
        t = np.array(targets, dtype=np.float64)
        idx = np.clip(np.searchsorted(arr, t), 0, len(arr) - 1)
        prev = np.maximum(idx - 1, 0)
        return np.where(np.abs(arr[prev] - t) < np.abs(arr[idx] - t), prev, idx)

    for tile in tiles:
        r_idx = _nearest_idx(lats_src, tile["lats"])
        c_idx = _nearest_idx(lons_src, tile["lons"])

        vars_payload = {}
        for var_name, cube in data_by_var.items():
            sc = scales.get(var_name, 10)
            # (n_steps, n_members, n_tlat, n_tlon) -> düzleştirilmiş kompakt liste
            sub = cube[:, :, r_idx, :][:, :, :, c_idx]
            scaled = np.rint(sub * sc)
            flat = [None if np.isnan(v) else int(v) for v in scaled.ravel()]
            vars_payload[var_name] = flat

        payload = {
            "schemaVersion": "1.0",
            "model": model_key,
            "runIso": run_iso,
            "runId": run_id,
            "stepsHours": steps_hours,
            "members": member_ids,
            "lats": tile["lats"],
            "lons": tile["lons"],
            "scale": 10,
            "shape": [len(steps_hours), len(member_ids), len(tile["lats"]), len(tile["lons"])],
            "vars": vars_payload,
        }
        local_p = os.path.join(tmpdir, f"{tile['key']}.json")
        with open(local_p, "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))
        upload_queue.append(
            (local_p, f"v1/ensemble/{model_key}/{run_id}/{tile['key']}.json", "application/json", 21600)
        )

    upload_files_parallel(upload_queue, max_workers=12)

    manifest = {
        "schemaVersion": "1.0",
        "model": model_key,
        "label": label,
        "runIso": run_iso,
        "runId": run_id,
        "updatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "stepsHours": steps_hours,
        "memberCount": len(member_ids),
        "members": member_ids,
        "vars": list(data_by_var.keys()),
        "scale": 10,
        "trBbox": list(TR_BBOX),
        "tileRules": {"trStepDeg": 1, "euStepDeg": 3},
        "pathTemplate": f"v1/ensemble/{model_key}/{run_id}/{{tileKey}}.json",
        "tileKeys": [t["key"] for t in tiles],
        "attribution": attribution,
    }
    upload_json(f"v1/manifests/ens_{model_key}.json", manifest, max_age=300)
    return manifest
