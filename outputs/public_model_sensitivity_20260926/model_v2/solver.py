"""Run a documented P0 TOA check using native ACM-COM gas and surface inputs."""
from pathlib import Path
import argparse
import csv
import json

import numpy as np
from climlab_rrtmg import rrtmg_sw

HERE = Path(__file__).resolve().parent
BASE = HERE / "solver_pilot_20260924"


def solve(a, aerosol_optics=None, clouds=False, cloud_radius_clip=False,
             liquid_path_scale=1.0, ice_path_scale=1.0, ice_scheme=1,
             cloud_optics=None):
    # ACM-COM grids run top to surface; RRTMG expects surface to top.
    rev = lambda name: np.asarray(a[name], dtype=float)[::-1][None, :]
    nlay = len(a["pressure_layer_pa"])
    ngpt = int(rrtmg_sw.parrrsw.ngptsw)
    nbnd = int(rrtmg_sw.parrrsw.nbndsw)
    naerec = int(rrtmg_sw.parrrsw.naerec)
    p = rev("pressure_layer_pa") / 100
    pl = rev("pressure_level_pa") / 100
    t = rev("temperature_layer_k")
    tl = rev("temperature_level_k")
    q = rev("specific_humidity")
    h2o = q / (1 - q) * 28.97 / 18.01528
    gas = [rev(x) for x in ["o3_vmr", "co2_vmr", "ch4_vmr", "n2o_vmr", "o2_vmr"]]
    alb = lambda name: np.array([float(a[name])])
    coszen = np.array([np.cos(np.deg2rad(float(a["solar_zenith_deg"])))])
    zero3 = np.zeros((ngpt, 1, nlay))
    zero2 = np.zeros((1, nlay))
    zeroa = np.zeros((1, nlay, nbnd))
    ecaer = np.zeros((1, nlay, naerec))
    icld = 0
    cldf = zero3.copy()
    ciwp = zero3.copy()
    clwp = zero3.copy()
    reic = zero2.copy()
    relq = zero2.copy()
    if clouds:
        dz = -np.diff(np.asarray(a["height_level_m"], float))
        flag = np.asarray(a["cloud_flag"], int)
        liquid = np.asarray(a["liquid_water_content_kgm3"], float)
        ice = np.asarray(a["ice_water_content_kgm3"], float)
        rl = np.asarray(a["liquid_effective_radius_m"], float)
        ri = np.asarray(a["ice_effective_radius_m"], float)
        if not np.all(np.isin(flag, [0, 1])) or np.any(dz <= 0):
            raise ValueError("Invalid cloud flag or layer thickness")
        if any(np.any(~np.isfinite(x)) or np.any((x < 0) | (x > 1e6))
               for x in (liquid, ice, rl, ri)):
            raise ValueError("Invalid cloud water content or radius")
        cldf[:] = flag[::-1][None, None, :]
        ciwp[:] = (ice * dz * 1000 * ice_path_scale)[::-1][None, None, :]
        clwp[:] = (liquid * dz * 1000 * liquid_path_scale)[::-1][None, None, :]
        reic_values = ri * 1e6
        if ice_scheme == 3:
            reic_values *= 1.0315  # Fu generalized effective size from effective radius.
        relq_values = rl * 1e6
        if cloud_radius_clip:
            ice_bounds = (5, 140) if ice_scheme == 3 else ((5, 131) if ice_scheme == 2 else (15, 100))
            reic_values = np.where(ice > 0, np.clip(reic_values, *ice_bounds), reic_values)
            relq_values = np.where(liquid > 0, np.clip(relq_values, 2.5, 60), relq_values)
        reic[:] = reic_values[::-1][None, :]
        relq[:] = relq_values[::-1][None, :]
        icld = 1
    inflgsw = 2
    taucmcl = zero3.copy()
    ssacmcl = zero3.copy()
    asmcmcl = zero3.copy()
    fsfcmcl = zero3.copy()
    if cloud_optics is not None:
        if not clouds:
            raise ValueError("Cloud optical properties require clouds=True")
        if len(cloud_optics) == 3:
            cloud_tau, cloud_ssa, cloud_asym = cloud_optics
            cloud_forward = cloud_asym ** 2
        elif len(cloud_optics) == 4:
            cloud_tau, cloud_ssa, cloud_asym, cloud_forward = cloud_optics
        else:
            raise ValueError("Cloud optical properties need 3 or 4 arrays")
        if any(x.shape != (nlay, nbnd) or not np.all(np.isfinite(x))
               for x in (cloud_tau, cloud_ssa, cloud_asym, cloud_forward)):
            raise ValueError("Invalid cloud spectral arrays")
        if np.any(cloud_tau < 0) or np.any((cloud_ssa < 0) | (cloud_ssa > 1)) or \
           np.any((cloud_asym < -1) | (cloud_asym > 1)) or np.any((cloud_forward < 0) | (cloud_forward > 1)):
            raise ValueError("Cloud optical values out of range")
        for band in range(nbnd):
            start = 0 if band == 0 else int(getattr(rrtmg_sw.parrrsw, f"ngs{band+15}"))
            end = int(getattr(rrtmg_sw.parrrsw, f"ngs{band+16}"))
            taucmcl[start:end, 0, :] = cloud_tau[::-1, band]
            ssacmcl[start:end, 0, :] = cloud_ssa[::-1, band]
            asmcmcl[start:end, 0, :] = cloud_asym[::-1, band]
            fsfcmcl[start:end, 0, :] = cloud_forward[::-1, band]
        cldf[:] = np.any(cloud_tau > 0, axis=1)[::-1][None, None, :]
        inflgsw = 0
    iaer = 0
    if aerosol_optics is not None:
        tau, ssa, asym = aerosol_optics
        for array in (tau, ssa, asym):
            if array.shape != (nlay, nbnd) or not np.all(np.isfinite(array)):
                raise ValueError("Invalid aerosol optical array")
        if np.any(tau < 0) or np.any((ssa < 0) | (ssa > 1)) or np.any((asym < -1) | (asym > 1)):
            raise ValueError("Aerosol optical values out of range")
        zeroa = tau[::-1][None, :, :].copy()
        ssaa = ssa[::-1][None, :, :].copy()
        asma = asym[::-1][None, :, :].copy()
        iaer = 10
    else:
        ssaa = zeroa.copy()
        asma = zeroa.copy()
    up, down, heating, clear_up, clear_down, clear_heating = rrtmg_sw.climlab_rrtmg_sw(
        1, nlay, icld, iaer, p, pl, t, tl, alb("surface_temperature_k"),
        h2o, *gas,
        alb("albedo_vis_direct"), alb("albedo_vis_diffuse"),
        alb("albedo_nir_direct"), alb("albedo_nir_diffuse"),
        coszen, np.array([1.]), 0, float(a["irradiance_solar_wm2"]), -1,
        inflgsw, ice_scheme, 1, cldf, taucmcl, ssacmcl, asmcmcl, fsfcmcl,
        ciwp, clwp, reic, relq,
        zeroa.copy(), ssaa, asma, ecaer,
        np.ones(nbnd), np.ones(2), np.array(1.))
    downward=np.array(down[0, ::-1]);upward=np.array(up[0, ::-1]);hr=np.array(heating[0, ::-1])
    net=downward-upward
    derived=9.8066*86400/1004.*(net[:-1]-net[1:])/np.diff(a['pressure_level_pa'])
    return dict(down=downward,up=upward,heating_k_day=hr,
                heating_interior_closure_k_day=float(np.max(abs(hr[1:]-derived[1:]))),
                top_layer_flux_divergence_k_day=float(derived[0]))

