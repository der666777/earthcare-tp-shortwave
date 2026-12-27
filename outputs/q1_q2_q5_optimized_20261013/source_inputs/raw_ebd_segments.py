import numpy as np
from screen_annual_native_tracks import read
from extract_annual_ebd_targets import edges
def edge_arrays(h):return edges(h)
def one(g,field,j):return np.asarray(read(g[field],j),dtype=float)

def ebd_segments(g, j, top):
    h = np.asarray(read(g["height"], j), dtype=float)
    lo, hi = edge_arrays(h[None, :])
    lo, hi = lo[0], hi[0]
    sc = read(g["simple_classification"], j)
    ray = read(g["rayleigh_detection_status"], j)
    mie = read(g["mie_detection_status"], j)
    q = read(g["quality_status"], j)
    eq = read(g["extended_data_quality_status"], j)
    ext = one(g, "particle_extinction_coefficient_355nm", j)
    err = one(g, "particle_extinction_coefficient_355nm_error", j)
    valid = ((sc == 3) & (ray == 1) & np.isin(mie, [0, 1]) & (q == 0) & (eq == 0)
             & np.isfinite(ext) & (ext >= 0) & np.isfinite(err) & (err >= 0)
             & np.isfinite(lo) & np.isfinite(hi) & (hi > lo))
    segments = []
    for group in np.split(np.flatnonzero(valid), np.flatnonzero(np.diff(np.flatnonzero(valid)) > 1) + 1):
        if len(group) < 2:
            continue
        bottom, ceiling = float(np.min(lo[group])), float(np.max(hi[group]))
        if bottom < top + 300 or bottom >= top + 3000 or ceiling <= top + 300:
            continue
        segments.append((bottom, ceiling, float(np.sum(ext[group] * (hi[group] - lo[group])))))
    if not segments:
        raise ValueError("No qualifying complete EBD segment")
    return np.asarray(segments, dtype=float), h, ext, err
