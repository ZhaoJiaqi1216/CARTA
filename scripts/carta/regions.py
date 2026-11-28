"""Build multi-resolution tokens from a single scan's XYZ, without reading labels."""
from pathlib import Path
import fcntl

import numpy as np

LEVELS = (2, 4)
CHUNK = 300_000
# Columns: center xyz, diagonal covariance xyz, cross covariance xy/xz/yz,
# log occupied fraction, grid resolution, log building diameter.
WIDTH = 12


def summarize(pos):
    low, high = pos.min(0).astype('d'), pos.max(0).astype('d')
    midpoint = (low + high) / 2
    span = np.maximum(high - low, 1e-6)
    diameter = max(float(span.max()), .02)
    size = sum(level**3 for level in LEVELS)
    count = np.zeros(size, dtype=np.int64)
    moments = np.zeros((size, 9), dtype=np.float64)
    for start in range(0, len(pos), CHUNK):
        pts = np.asarray(pos[start:start + CHUNK], dtype=np.float64)
        unit = (pts - low) / span
        x, y, z = ((pts - midpoint) / diameter).T
        terms = (x, y, z, x*x, y*y, z*z, x*y, x*z, y*z)
        offset = 0
        for level in LEVELS:
            i, j, k = np.clip((unit * level).astype(np.int32), 0, level-1).T
            ids = (i*level + j)*level + k
            length = level**3
            sl = slice(offset, offset+length)
            count[sl] += np.bincount(ids, minlength=length)
            for col, values in enumerate(terms):
                moments[sl, col] += np.bincount(ids, weights=values, minlength=length)
            offset += length
    moments /= np.maximum(count[:, None], 1)
    x, y, z = moments[:, :3].T
    moments[:, 3:] -= np.column_stack((x*x, y*y, z*z, x*y, x*z, y*z))
    moments[:, 3:6] = moments[:, 3:6].clip(min=0)
    level_code = np.repeat(np.arange(len(LEVELS)), [q**3 for q in LEVELS])
    features = np.column_stack((moments, np.log(np.maximum(count, 1)/len(pos)),
                                level_code, np.full(size, np.log1p(diameter))))
    assert all(count[level_code == i].sum() == len(pos) for i in range(len(LEVELS)))
    return dict(features=features.astype('f4'), valid=count > 0, center=midpoint.astype('f4'),
                diameter=np.float32(diameter))


class RegionBank:
    def __init__(self, scene_path):
        path = scene_path/'pos.npy'
        dest = Path('carta/region_cache/v1')/scene_path.parent.name/scene_path.name
        dest.mkdir(parents=True, exist_ok=True)
        stat = path.stat()
        cache = dest/f'{stat.st_size}_{stat.st_mtime_ns}.npz'
        with (dest/'cache.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not cache.exists():
                tmp = dest/'building.partial.npz'
                np.savez(tmp, **summarize(np.load(path, mmap_mode='r')))
                tmp.replace(cache)
        with np.load(cache) as arrays:
            self.center = arrays['center']
            self.diameter = float(arrays['diameter'])
            self.valid = arrays['valid']
            self.frames = [arrays['features']]
        for _ in range(3):
            last = self.frames[-1]
            frame = last.copy()
            frame[:, 0], frame[:, 1] = -last[:, 1], last[:, 0]
            frame[:, 3], frame[:, 4] = last[:, 4], last[:, 3]
            frame[:, 6], frame[:, 7], frame[:, 8] = -last[:, 6], -last[:, 8], last[:, 7]
            self.frames.append(frame)

    def positions(self, xyz, turn):
        points = (xyz - self.center)/self.diameter
        for _ in range(turn):
            points[:, :2] = np.column_stack((-points[:, 1], points[:, 0]))
        return points
