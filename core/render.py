import json
import os
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter, uniform_filter
import contourpy

PALETTES = {
    "precip_rain": [
        (0.0,    0,   0,   0,   0),
        (0.08,   0,   0,   0,   0),
        (0.15, 165, 225, 155, 155),
        (0.8,   75, 185,  75, 195),
        (2.5,   25, 135,  45, 215),
        (6.0,  245, 220,  35, 230),
        (12.0, 245, 140,  15, 240),
        (22.0, 220,  35,  25, 248),
        (35.0, 155,  15,  45, 255),
        (60.0, 105,  10,  75, 255),
    ],
    "precip_mix": [
        (0.0,    0,   0,   0,   0),
        (0.08,   0,   0,   0,   0),
        (0.15, 250, 195, 230, 165),
        (0.6,  245, 130, 200, 200),
        (2.0,  225,  60, 165, 225),
        (5.0,  185,  25, 135, 240),
        (12.0, 135,  10, 105, 255),
    ],
    "precip_snow": [
        (0.0,    0,   0,   0,   0),
        (0.05,   0,   0,   0,   0),
        (0.10, 195, 238, 255, 165),
        (0.4,  115, 205, 255, 205),
        (1.2,   45, 145, 248, 225),
        (3.0,   30,  85, 225, 240),
        (6.0,   55,  40, 190, 250),
        (12.0,  95,  25, 165, 255),
    ],
    "precip_rate": [
        (0.0,    0,   0,   0,   0),
        (0.08,   0,   0,   0,   0),
        (0.2,  165, 215, 165, 160),
        (0.8,   70, 175,  75, 195),
        (2.0,   20, 130,  50, 215),
        (4.0,   50, 160, 235, 225),
        (8.0,   20,  85, 235, 235),
        (14.0, 250, 215,  30, 240),
        (22.0, 245, 120,  15, 245),
        (35.0, 215,  25,  25, 250),
        (55.0, 150,  15, 165, 255),
        (80.0, 235, 140, 245, 255),
    ],
    "precip_24h": [
        (0.0,   0,   0,   0,   0),
        (0.2,   0,   0,   0,   0),
        (0.5, 165, 215, 165, 165),
        (2.0,  70, 175,  75, 200),
        (7.0,  20, 130,  50, 215),
        (12.0, 50, 160, 235, 225),
        (20.0, 20,  85, 235, 235),
        (30.0,250, 215,  30, 240),
        (45.0,245, 120,  15, 245),
        (65.0,215,  25,  25, 250),
        (95.0,150,  15, 165, 255),
        (150.,235, 140, 245, 255),
    ],
    "snow_24h": [
        (0.0,   0,   0,   0,   0),
        (0.3,   0,   0,   0,   0),
        (0.8, 190, 235, 255, 185),
        (2.5, 115, 200, 255, 210),
        (6.0,  45, 135, 245, 225),
        (12.0, 85,  75, 230, 235),
        (22.0,165,  45, 215, 245),
        (35.0,220,  35, 135, 250),
        (55.0,250, 165, 225, 255),
        (90.0,255, 245, 255, 255),
    ],
    "wind10m": [
        (0.0,   0,   0,   0,   0),
        (12.0,  0,   0,   0,   0),
        (18.0, 75, 195, 180, 145),
        (28.0, 45, 175, 115, 180),
        (38.0,235, 215,  45, 210),
        (52.0,245, 130,  20, 230),
        (70.0,220,  30,  30, 245),
        (90.0,175,  20, 175, 255),
        (120.,110,  15, 130, 255),
    ],
    "jet300": [
        (0.0,   0,   0,   0,   0),
        (65.0,  0,   0,   0,   0),
        (80.0, 55, 185, 215, 140),
        (110., 45, 130, 245, 185),
        (145.,110,  75, 240, 215),
        (185.,185,  45, 215, 235),
        (230.,235,  55, 145, 245),
        (280.,255, 185, 235, 255),
    ],
    "cape": [
        (0.0,   0,   0,   0,   0),
        (50.0,  0,   0,   0,   0),
        (120.,115, 210, 115, 150),
        (350.,235, 215,  50, 195),
        (750.,245, 135,  25, 220),
        (1400.,225, 40,  35, 235),
        (2400.,185, 25, 175, 245),
        (3600.,245,155, 245, 255),
    ],
    "tcc": [
        (0.0,  210, 222, 236,   0),
        (15.0, 210, 222, 236,   0),
        (35.0, 200, 214, 230,  70),
        (65.0, 215, 226, 238, 135),
        (88.0, 232, 240, 248, 185),
        (100., 245, 248, 252, 215),
    ],
    "rh850": [
        (0.0,   0,   0,   0,   0),
        (45.0,  0,   0,   0,   0),
        (58.0, 95, 195, 210, 115),
        (72.0, 45, 165, 230, 165),
        (85.0, 35, 115, 235, 205),
        (94.0, 75,  75, 225, 230),
        (100.,135,  65, 230, 245),
    ],
    "snow_level": [
        (0.0,  220, 248, 255, 220),
        (250., 135, 215, 255, 215),
        (600.,  50, 145, 245, 215),
        (1000., 45, 190, 170, 210),
        (1400., 95, 205,  95, 205),
        (1800.,230, 215,  55, 205),
        (2400.,245, 135,  30, 210),
        (3200.,210,  55,  35, 215),
        (4200.,135,  25,  45, 220),
    ],
    "t850": [
        (-24.0, 180, 190, 255, 220),
        (-16.0, 110,  70, 225, 220),
        (-12.0,  45,  55, 215, 220),
        (-8.0,   25, 130, 235, 220),
        (-4.0,   55, 205, 235, 215),
        (0.0,   195, 245, 245, 210),
        (4.0,    90, 205, 105, 215),
        (8.0,   220, 225,  60, 220),
        (12.0,  245, 155,  30, 225),
        (16.0,  225,  55,  30, 230),
        (22.0,  155,  15,  65, 235),
        (28.0,   95,  10,  95, 240),
    ],
    "t2m": [
        (-20.0, 165, 185, 255, 220),
        (-12.0,  85,  60, 220, 220),
        (-6.0,   30, 105, 230, 220),
        (0.0,   145, 225, 250, 215),
        (5.0,    75, 195, 115, 215),
        (10.0,  160, 220,  70, 215),
        (16.0,  245, 215,  45, 220),
        (22.0,  245, 135,  25, 225),
        (28.0,  220,  45,  30, 230),
        (35.0,  145,  15,  65, 235),
        (42.0,   85,  10,  95, 240),
    ],
    "t500": [
        (-44.0, 225, 195, 255, 225),
        (-38.0, 155,  75, 235, 225),
        (-32.0,  65,  55, 220, 225),
        (-26.0,  30, 125, 235, 220),
        (-20.0,  55, 200, 230, 215),
        (-15.0,  90, 210, 125, 215),
        (-10.0, 230, 220,  60, 220),
        (-5.0,  245, 130,  30, 225),
        (0.0,   215,  45,  35, 230),
    ],
    "z500_fill": [
        (500.0, 145,  60, 225, 220),
        (516.0,  60,  65, 225, 220),
        (528.0,  30, 125, 235, 215),
        (540.0,  45, 195, 220, 215),
        (552.0,  85, 205, 115, 215),
        (564.0, 220, 220,  60, 215),
        (576.0, 245, 145,  35, 220),
        (588.0, 225,  55,  40, 225),
        (600.0, 155,  25,  80, 230),
    ],
}

LAYER_META = {
    "t850": ("webp", "°C", False),
    "t2m": ("webp", "°C", False),
    "wind10m": ("webp", "km/sa", False),
    "jet300": ("webp", "km/sa", False),
    "cape": ("webp", "J/kg", False),
    "tcc": ("webp", "%", False),
    "rh850": ("webp", "%", False),
    "snow_level": ("webp", "m", False),
    "precip_rate": ("webp", "mm/sa", False),
    "precip_24h": ("webp", "mm", True),
    "snow_24h": ("webp", "cm", True),
    "mslp": ("geojson", "hPa", False),
    "z500": ("geojson", "dam", False),
    "t500": ("webp", "°C", False),
    "z500_fill": ("webp", "dam", False),
}


def _to_xyz(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    lat = np.deg2rad(lat_deg)
    lon = np.deg2rad(lon_deg)
    cos_lat = np.cos(lat)
    return np.column_stack((cos_lat * np.cos(lon), cos_lat * np.sin(lon), np.sin(lat)))


def mercator_grid(bbox: list[float], width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    west, south, east, north = bbox
    lons = np.linspace(west, east, width, dtype=np.float64)

    def lat_to_y(lat_d):
        r = np.deg2rad(lat_d)
        return np.log(np.tan(np.pi / 4.0 + r / 2.0))

    y_vals = np.linspace(lat_to_y(north), lat_to_y(south), height, dtype=np.float64)
    lats = np.rad2deg(2.0 * np.arctan(np.exp(y_vals)) - np.pi / 2.0)
    return lons, lats


class IcosahedralRegridder:
    def __init__(self, clat: np.ndarray, clon: np.ndarray, bbox: list[float], width: int, height: int):
        west, south, east, north = bbox
        margin = 1.2
        mask = (
            (clat >= south - margin)
            & (clat <= north + margin)
            & (clon >= west - margin)
            & (clon <= east + margin)
        )
        self.src_idx = np.nonzero(mask)[0]
        self.lons, self.lats = mercator_grid(bbox, width, height)
        self.shape = (height, width)

        lon2d, lat2d = np.meshgrid(self.lons, self.lats)
        tree = cKDTree(_to_xyz(clat[self.src_idx], clon[self.src_idx]))
        dists, nn = tree.query(_to_xyz(lat2d.ravel(), lon2d.ravel()), k=4, workers=-1)

        weights = 1.0 / np.maximum(dists, 1e-7) ** 2
        weights /= weights.sum(axis=1, keepdims=True)

        self.nn = nn.astype(np.int32)
        self.weights = weights.astype(np.float32)

    def apply(self, raw_values: np.ndarray) -> np.ndarray:
        sub = raw_values[self.src_idx]
        return np.sum(sub[self.nn] * self.weights, axis=1).reshape(self.shape)


class RegularLatLonRegridder:
    def __init__(self, src_lats_asc: np.ndarray, src_lons_asc: np.ndarray, bbox: list[float], width: int, height: int):
        self.src_lats = src_lats_asc
        self.src_lons = src_lons_asc
        self.lons, self.lats = mercator_grid(bbox, width, height)
        self.shape = (height, width)

        lon2d, lat2d = np.meshgrid(self.lons, self.lats)
        self.pts = np.column_stack((lat2d.ravel(), lon2d.ravel()))

    def apply(self, grid_2d: np.ndarray) -> np.ndarray:
        interp = RegularGridInterpolator(
            (self.src_lats, self.src_lons),
            grid_2d,
            method="linear",
            bounds_error=False,
            fill_value=np.nan,
        )
        return interp(self.pts).reshape(self.shape).astype(np.float32)


def compute_wet_bulb_stull(t_c: np.ndarray, rh_pct: np.ndarray | None) -> np.ndarray:
    if rh_pct is None:
        rh = np.full_like(t_c, 85.0, dtype=np.float32)
    else:
        rh = np.where(np.isnan(rh_pct), 85.0, rh_pct)
    rh = np.clip(rh, 5.0, 100.0)
    t = np.clip(t_c, -40.0, 50.0)
    tw = (
        t * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
        + np.arctan(t + rh)
        - np.arctan(rh - 1.676331)
        + 0.00391838 * np.power(rh, 1.5) * np.arctan(0.023101 * rh)
        - 4.686035
    )
    return np.minimum(tw, t_c).astype(np.float32)


def compute_snow_step_cm(
    step_prec_mm: np.ndarray,
    t2m_c: np.ndarray,
    rh2m_pct: np.ndarray | None,
    w10_kmh: np.ndarray | None,
    t_levels_c: list[np.ndarray | None],
) -> np.ndarray:
    tw = compute_wet_bulb_stull(t2m_c, rh2m_pct)
    f_snow = np.clip((1.5 - tw) / 2.0, 0.0, 1.0)

    warm_nose = np.zeros_like(t2m_c, dtype=bool)
    for t_lv in t_levels_c[:2]:
        if t_lv is not None:
            warm_nose |= (t_lv > 1.5) & (t2m_c <= 0.0)
    f_snow = np.where(warm_nose, 0.0, f_snow)

    t_max_c = t2m_c.copy()
    for t_lv in t_levels_c:
        if t_lv is not None:
            t_max_c = np.fmax(t_max_c, t_lv)
    t_max_k = t_max_c + 273.15

    slr0 = np.where(t_max_k > 271.16, 12.0 + 2.0 * (271.16 - t_max_k), 12.0 + (271.16 - t_max_k))
    if w10_kmh is not None:
        w = np.nan_to_num(w10_kmh, nan=10.0)
        wind_fac = np.where(w > 25.0, np.maximum(0.65, 1.0 - 0.012 * (w - 25.0)), 1.0)
    else:
        wind_fac = 1.0
    slr = np.clip(slr0 * wind_fac, 5.0, 20.0)

    prec = np.maximum(0.0, np.nan_to_num(step_prec_mm, nan=0.0))
    return (prec * f_snow * slr / 10.0).astype(np.float32)


def compute_snow_level_m(
    t2m_c: np.ndarray,
    rh2m_pct: np.ndarray | None,
    orog_m: np.ndarray | None,
    level_pairs: list[tuple[np.ndarray | None, np.ndarray | None]],
) -> np.ndarray:
    tw_sfc = compute_wet_bulb_stull(t2m_c, rh2m_pct)
    z_sfc = np.zeros_like(t2m_c, dtype=np.float32) if orog_m is None else np.maximum(0.0, np.nan_to_num(orog_m, nan=0.0))

    found = tw_sfc <= 0.5
    snow_lvl = np.where(found, 0.0, np.nan).astype(np.float32)

    z_lo = z_sfc.copy()
    t_lo = tw_sfc.copy()

    for gh_m, t_lv in level_pairs:
        if gh_m is None or t_lv is None:
            continue
        valid_hi = (~np.isnan(gh_m)) & (~np.isnan(t_lv)) & (gh_m > z_lo + 40.0)
        cross = (~found) & valid_hi & (t_lv <= 0.5) & (t_lo > 0.5)
        if np.any(cross):
            frac = np.clip((t_lo - 0.5) / np.maximum(t_lo - t_lv, 0.1), 0.0, 1.0)
            z_cross = z_lo + frac * (gh_m - z_lo)
            snow_lvl = np.where(cross, z_cross, snow_lvl)
            found |= cross

        advance = (~found) & valid_hi
        z_lo = np.where(advance, gh_m, z_lo)
        t_lo = np.where(advance, t_lv, t_lo)

    fallback = z_sfc + np.maximum(0.0, tw_sfc - 0.5) / 0.006
    snow_lvl = np.where(np.isnan(snow_lvl), fallback, snow_lvl)
    return np.clip(snow_lvl, 0.0, 4500.0).astype(np.float32)


def _apply_palette(flat: np.ndarray, palette_name: str) -> np.ndarray:
    stops = PALETTES[palette_name]
    vals = np.array([s[0] for s in stops], dtype=np.float32)
    rgba_stops = np.array([s[1:] for s in stops], dtype=np.float32)

    safe = np.nan_to_num(flat, nan=vals[0])
    out = np.empty((safe.size, 4), dtype=np.uint8)
    for ch in range(4):
        out[:, ch] = np.clip(np.interp(safe, vals, rgba_stops[:, ch]), 0, 255).astype(np.uint8)
    return out


def colorize_to_webp(grid: np.ndarray, palette_name: str, out_path: str, quality: int = 86) -> None:
    out = _apply_palette(grid.ravel(), palette_name)
    img = Image.fromarray(out.reshape(grid.shape[0], grid.shape[1], 4), mode="RGBA")
    img.save(out_path, format="WEBP", quality=quality, method=4)


def colorize_precip_phase_to_webp(
    rate_grid: np.ndarray,
    t2m_grid: np.ndarray,
    rh2m_grid: np.ndarray | None,
    t925_grid: np.ndarray | None,
    t850_grid: np.ndarray | None,
    out_path: str,
    quality: int = 86,
) -> None:
    """Anlık yağış şiddetini ıslak hazne (Tw) ve sıcak buruna göre Yağmur / KKY / Kar olarak boyar."""
    tw = compute_wet_bulb_stull(t2m_grid, rh2m_grid)
    warm_nose = np.zeros_like(t2m_grid, dtype=bool)
    if t925_grid is not None:
        warm_nose |= (~np.isnan(t925_grid)) & (t925_grid > 1.5) & (t2m_grid <= 0.0)
    if t850_grid is not None:
        warm_nose |= (~np.isnan(t850_grid)) & (t850_grid > 1.5) & (t2m_grid <= 0.0)

    is_snow = (~warm_nose) & (~np.isnan(tw)) & (tw <= 0.0)
    is_mix = warm_nose | ((~np.isnan(tw)) & (tw > 0.0) & (tw <= 1.5))

    flat_rate = np.maximum(0.0, np.nan_to_num(rate_grid.ravel(), nan=0.0))
    out = _apply_palette(flat_rate, "precip_rain")

    mix_mask = is_mix.ravel()
    if np.any(mix_mask):
        out[mix_mask] = _apply_palette(flat_rate[mix_mask], "precip_mix")

    snow_mask = is_snow.ravel()
    if np.any(snow_mask):
        out[snow_mask] = _apply_palette(flat_rate[snow_mask], "precip_snow")

    img = Image.fromarray(out.reshape(rate_grid.shape[0], rate_grid.shape[1], 4), mode="RGBA")
    img.save(out_path, format="WEBP", quality=quality, method=4)


def _detect_pressure_centers(
    z: np.ndarray,
    x_asc: np.ndarray,
    y_asc: np.ndarray,
    prop_name: str = "hpa",
    high_min: float = 1016.0,
    low_max: float = 1012.0,
    min_prom: float = 1.1,
) -> list[dict]:
    """MSLP (hPa) alanında yerel Yüksek (Y/H) ve Alçak (A/L) merkezlerini çıkarır."""
    h, w = z.shape
    if h < 15 or w < 15:
        return []

    win = max(13, min(27, min(h, w) // 5) | 1)
    margin = max(3, win // 4)
    local_mean = uniform_filter(z, size=win, mode="nearest")
    max_f = maximum_filter(z, size=win, mode="nearest")
    min_f = minimum_filter(z, size=win, mode="nearest")

    inner = np.zeros_like(z, dtype=bool)
    inner[margin : h - margin, margin : w - margin] = True

    centers: list[dict] = []

    def _pick(mask: np.ndarray, is_high: bool):
        pts = np.argwhere(mask)
        cands = sorted(
            [(float(z[r, c]), int(r), int(c)) for r, c in pts],
            key=lambda item: item[0],
            reverse=is_high,
        )
        kept: list[tuple[int, int]] = []
        min_sep_sq = (win * 0.7) ** 2
        for val, r, c in cands:
            if any((r - kr) ** 2 + (c - kc) ** 2 < min_sep_sq for kr, kc in kept):
                continue
            kept.append((r, c))
            centers.append(
                {
                    "type": "Feature",
                    "properties": {
                        "kind": "center",
                        "type": "H" if is_high else "L",
                        "label": "Y" if is_high else "A",
                        prop_name: int(round(val)),
                    },
                    "geometry": {
                        "type": "Point",
                        "coordinates": [round(float(x_asc[c]), 3), round(float(y_asc[r]), 3)],
                    },
                }
            )
            if len(kept) >= 6:
                break

    high_mask = inner & (z == max_f) & (z >= high_min) & ((z - local_mean) >= min_prom)
    low_mask = inner & (z == min_f) & (z <= low_max) & ((local_mean - z) >= min_prom)
    _pick(high_mask, is_high=True)
    _pick(low_mask, is_high=False)
    return centers


def export_contours_geojson(
    field_2d: np.ndarray,
    lons: np.ndarray,
    lats: np.ndarray,
    out_path: str,
    step: int = 4,
    prop_name: str = "hpa",
    sigma: float = 1.6,
    detect_centers: bool = False,
    high_min: float = 1016.0,
    low_max: float = 1012.0,
    min_prom: float = 1.1,
) -> None:
    stride = max(1, field_2d.shape[1] // 300)
    z_raw = field_2d[::-stride, ::stride]
    if np.all(np.isnan(z_raw)):
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"type": "FeatureCollection", "features": []}, f)
        return

    if np.any(np.isnan(z_raw)):
        z_raw = np.where(np.isnan(z_raw), float(np.nanmedian(z_raw)), z_raw)

    z = gaussian_filter(z_raw.astype(np.float32), sigma=sigma)
    y_asc = lats[::-stride]
    x_asc = lons[::stride]

    cg = contourpy.contour_generator(x=x_asc, y=y_asc, z=z)
    lo = int(np.floor(np.nanmin(z) / step) * step)
    hi = int(np.ceil(np.nanmax(z) / step) * step)

    features = []
    for level in range(lo, hi + 1, step):
        for line in cg.lines(float(level)):
            if len(line) < 4:
                continue
            coords = [[round(float(pt[0]), 3), round(float(pt[1]), 3)] for pt in line]
            features.append(
                {
                    "type": "Feature",
                    "properties": {prop_name: level},
                    "geometry": {"type": "LineString", "coordinates": coords},
                }
            )

    if detect_centers:
        features.extend(
            _detect_pressure_centers(
                z, x_asc, y_asc,
                prop_name=prop_name, high_min=high_min, low_max=low_max, min_prom=min_prom,
            )
        )

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": features}, f, separators=(",", ":"))


def export_isobars_geojson(
    mslp_hpa: np.ndarray, lons: np.ndarray, lats: np.ndarray, out_path: str, step_hpa: int = 4
) -> None:
    export_contours_geojson(mslp_hpa, lons, lats, out_path, step=step_hpa, prop_name="hpa", detect_centers=True)


def render_step_maps(
    model_key: str,
    run_id: str,
    step: int,
    regridders: dict,
    fields: dict[str, np.ndarray | None],
    tmpdir: str,
    upload_queue: list[tuple[str, str, str, int]],
    rendered_layers: set[str] | None = None,
) -> None:
    webp_layers = (
        "t850", "t500", "z500_fill", "t2m",
        "wind10m", "jet300", "cape", "tcc", "rh850",
        "snow_level", "precip_rate", "precip_24h", "snow_24h",
    )
    shared_keys = {"t2m", "t850", "t925", "rh2m"}

    for dom_name, reg in regridders.items():
        prefix = f"v1/maps/{model_key}/{run_id}/{dom_name}"
        cached_reg: dict[str, np.ndarray] = {}

        def _reg_field(key: str) -> np.ndarray | None:
            if key in cached_reg:
                return cached_reg[key]
            raw = fields.get(key)
            if raw is None:
                return None
            val = reg.apply(raw)
            if key in shared_keys:
                cached_reg[key] = val
            return val

        for lyr in webp_layers:
            if fields.get(lyr) is None:
                continue
            out_p = os.path.join(tmpdir, f"{dom_name}_{lyr}_f{step:03d}.webp")
            if lyr == "precip_rate" and fields.get("t2m") is not None:
                colorize_precip_phase_to_webp(
                    _reg_field("precip_rate"),
                    _reg_field("t2m"),
                    _reg_field("rh2m"),
                    _reg_field("t925"),
                    _reg_field("t850"),
                    out_p,
                )
            else:
                colorize_to_webp(_reg_field(lyr), lyr, out_p)
            upload_queue.append((out_p, f"{prefix}/{lyr}_f{step:03d}.webp", "image/webp", 21600))
            if rendered_layers is not None:
                rendered_layers.add(lyr)

        mslp = fields.get("mslp")
        if mslp is not None:
            out_p = os.path.join(tmpdir, f"{dom_name}_mslp_f{step:03d}.geojson")
            export_contours_geojson(
                reg.apply(mslp), reg.lons, reg.lats, out_p,
                step=4, prop_name="hpa", detect_centers=True,
                high_min=1016.0, low_max=1012.0, min_prom=1.1,
            )
            upload_queue.append((out_p, f"{prefix}/mslp_f{step:03d}.geojson", "application/geo+json", 21600))
            if rendered_layers is not None:
                rendered_layers.add("mslp")

        z500_dam = fields.get("z500_dam")
        if z500_dam is not None:
            out_p = os.path.join(tmpdir, f"{dom_name}_z500_f{step:03d}.geojson")
            export_contours_geojson(
                reg.apply(z500_dam), reg.lons, reg.lats, out_p,
                step=4, prop_name="dam", detect_centers=False,
            )
            upload_queue.append((out_p, f"{prefix}/z500_f{step:03d}.geojson", "application/geo+json", 21600))
            if rendered_layers is not None:
                rendered_layers.add("z500")


def build_manifest_layers(sorted_map_steps: list[int], available_layers: set[str] | None = None) -> dict:
    steps_24h = [h for h in sorted_map_steps if h >= 24]
    out = {}
    for lyr, (fmt, unit, is_24h) in LAYER_META.items():
        if available_layers is not None and lyr not in available_layers:
            continue
        entry = {
            "format": fmt,
            "unit": unit,
            "steps": steps_24h if is_24h else sorted_map_steps,
        }
        if lyr == "precip_rate":
            entry["multiPhase"] = True
        out[lyr] = entry
    return out
