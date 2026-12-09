import json
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter
import contourpy

PALETTES = {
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
    """ICON üçgen ızgarasından Web Mercator piksellerine IDW eşleyici."""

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
    """ECMWF, GFS, GEM, ARPEGE düzenli (lat, lon) ızgaralarından Web Mercator'e bilinear eşleyici."""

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


def colorize_to_webp(grid: np.ndarray, palette_name: str, out_path: str, quality: int = 88) -> None:
    stops = PALETTES[palette_name]
    vals = np.array([s[0] for s in stops], dtype=np.float32)
    rgba_stops = np.array([s[1:] for s in stops], dtype=np.float32)

    flat = np.nan_to_num(grid.ravel(), nan=vals[0])
    out = np.empty((flat.size, 4), dtype=np.uint8)
    for ch in range(4):
        out[:, ch] = np.clip(np.interp(flat, vals, rgba_stops[:, ch]), 0, 255).astype(np.uint8)

    img = Image.fromarray(out.reshape(grid.shape[0], grid.shape[1], 4), mode="RGBA")
    img.save(out_path, format="WEBP", quality=quality, method=4)


def export_contours_geojson(
    field_2d: np.ndarray,
    lons: np.ndarray,
    lats: np.ndarray,
    out_path: str,
    step: int = 4,
    prop_name: str = "hpa",
    sigma: float = 1.6,
) -> None:
    stride = max(1, field_2d.shape[1] // 300)
    z = gaussian_filter(field_2d[::-stride, ::stride], sigma=sigma)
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

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": features}, f, separators=(",", ":"))


def export_isobars_geojson(
    mslp_hpa: np.ndarray, lons: np.ndarray, lats: np.ndarray, out_path: str, step_hpa: int = 4
) -> None:
    export_contours_geojson(mslp_hpa, lons, lats, out_path, step=step_hpa, prop_name="hpa")
