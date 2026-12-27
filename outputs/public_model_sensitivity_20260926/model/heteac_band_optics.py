"""Exploratory 8-wavelength HETEAC to RRTMG_SW 14-band mapping.

This is an approximation for development checks, not the operational 166-
wavelength ACM-RT mapping. Stratospheric aerosol classes are deliberately
unsupported until their optical model is verified.
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LUT = ROOT / "external_data" / "heteac" / "HETEAC_LUT_2.nc"
CACHE = Path(__file__).resolve().parent / "heteac_compact.npz"
SOLAR_CACHE = Path(__file__).resolve().parent / "ecrad_clouds_nrl2_bands.npz"

# RRTMG_SW band limits in cm-1, from the official rrtmg_sw_init.f90.
BAND_LIMITS = np.array([
    [2600, 3250], [3250, 4000], [4000, 4650], [4650, 5150],
    [5150, 6150], [6150, 7700], [7700, 8050], [8050, 12850],
    [12850, 16000], [16000, 22650], [22650, 29000],
    [29000, 38000], [38000, 50000], [820, 2600]], dtype=float)

# Fine weak, fine strong, coarse spherical, coarse nonspherical volume shares.
VMR = {
    1: [0.015, 0, 0.02, 0.965],  # dust
    2: [0, 0, 0.99, 0.01],       # sea salt
    3: [0.35, 0, 0.54, 0.10],    # continental pollution
    4: [0.19, 0.59, 0, 0.21],    # smoke
    5: [0, 0.12, 0, 0.88],       # dusty smoke
    6: [0.05, 0, 0.40, 0.55],    # dusty aerosol mix
}
CLASS_TO_TYPE = {**{x: x for x in VMR}, **{x + 9: x for x in VMR}}


def _solar_weight(wn):
    # Planck distribution for a 5778 K photosphere in wavenumber space.
    x = 1.438776877 * wn / 5778.0
    return wn**3 / np.expm1(x)


def _interp_component(wavelength_m, source_wavelength_m, value, log_value):
    # The measured LUT spans 355–2210 nm; hold endpoint values outside it.
    xs = np.log(source_wavelength_m)
    x = np.log(wavelength_m)
    if log_value:
        return np.exp(np.interp(x, xs, np.log(value)))
    return np.interp(x, xs, value)


def class_band_properties(solar_weight="blackbody"):
    if solar_weight not in ("blackbody", "nrl2"):
        raise ValueError("Unknown solar spectral weight")
    with np.load(CACHE) as f:
        wl = np.asarray(f["wavelength_m"], float)
        ext = np.asarray(f["component_extinction"], float)
        sca = np.asarray(f["component_scattering"], float)
        asym = np.asarray(f["component_asymmetry"], float)
    if solar_weight == "nrl2":
        with np.load(SOLAR_CACHE) as f:
            solar_wn = np.asarray(f["solar_wavenumber"], float)
            solar_ssi = np.asarray(f["solar_ssi"], float)
        if np.any(np.diff(solar_wn) <= 0) or np.any(solar_ssi < 0):
            raise ValueError("NRL2 solar spectrum invalid")

    properties = {}
    for aerosol_type, contribution in VMR.items():
        v = np.asarray(contribution, float)
        v /= v.sum()
        ext355 = float(ext[0] @ v)
        band_ext, band_sca, band_scat_g = [], [], []
        for lower, upper in BAND_LIMITS:
            if solar_weight == "nrl2":
                wn = np.unique(np.r_[lower, solar_wn[(solar_wn > lower) & (solar_wn < upper)], upper])
            else:
                wn = np.linspace(lower, upper, 41)
            wave = 0.01 / wn
            e = np.column_stack([_interp_component(wave, wl, ext[:, c], True)
                                 for c in range(4)])
            s = np.column_stack([_interp_component(wave, wl, sca[:, c], True)
                                 for c in range(4)])
            gg = np.column_stack([_interp_component(wave, wl, asym[:, c], False)
                                  for c in range(4)])
            w = (np.interp(wn, solar_wn, solar_ssi)
                 if solar_weight == "nrl2" else _solar_weight(wn))
            if solar_weight == "nrl2":
                norm = np.trapz(w, wn)
                weighted = lambda values: np.trapz(w * values, wn) / norm
            else:
                w /= w.sum()
                weighted = lambda values: np.sum(w * values)
            band_ext.append(weighted(e @ v))
            band_sca.append(weighted(s @ v))
            band_scat_g.append(weighted((s * gg) @ v))
        be = np.array(band_ext)
        bs = np.array(band_sca)
        properties[aerosol_type] = (be / ext355, np.clip(bs / be, 0, 1),
                                    np.clip(np.array(band_scat_g) / bs, -1, 1))
    return properties


def column_optics(column, properties, ignored_classes=()):
    cls = np.asarray(column["aerosol_classification"], int)
    ext = np.asarray(column["aerosol_extinction_per_m"], float)
    dz = -np.diff(np.asarray(column["height_level_m"], float))
    if len(dz) != len(cls) or np.any(dz <= 0):
        raise ValueError("Invalid descending layer height grid")
    tau = np.zeros((len(cls), 14))
    ssa = np.zeros_like(tau)
    asym = np.zeros_like(tau)
    for k in np.unique(cls):
        if k == 0 or k in ignored_classes:
            continue
        if k not in CLASS_TO_TYPE:
            raise ValueError(f"Unsupported aerosol class {k}")
        select = cls == k
        if not np.all(np.isfinite(ext[select])) or np.any(ext[select] < 0):
            raise ValueError(f"Invalid 355 nm extinction for class {k}")
        ratio, w0, g = properties[CLASS_TO_TYPE[k]]
        tau[select] = (ext[select] * dz[select])[:, None] * ratio
        ssa[select] = w0
        asym[select] = g
    return tau, ssa, asym
