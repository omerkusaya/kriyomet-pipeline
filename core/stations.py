class IcosahedralStationSampler:
    """ICON üçgen ızgarasından (CLAT/CLON) ~4.765 noktayı 3B küresel IDW ile <1 ms'de örnekler."""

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
