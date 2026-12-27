from pathlib import Path
import numpy as np
from raw_ebd_segments import ebd_segments
EPOCH=946684800.0

def good(a):
    a = np.asarray(a)
    return bool(np.all(np.isfinite(a)) and np.all(np.abs(a) < 1e30))

def longest_run_weighted(mask, thickness):
    best = current = 0.0
    for yes, dz in zip(mask, thickness):
        current = current + dz if yes else 0.0
        best = max(best, current)
    return float(best)

def retained_segment(mask, thickness, bottom, top, extinction):
    """Longest valid run, ties resolved by first occurrence from top to bottom."""
    best = (0.0, -1, -1)
    current = 0.0
    start = -1
    previous_bottom = np.nan
    for k, (yes, dz) in enumerate(zip(mask, thickness)):
        if yes:
            # Break when separate EBD segments leave a real vertical gap,
            # even if their intersecting COM layers happen to be adjacent.
            if start < 0 or top[k] < previous_bottom - 1.0:
                start = k
                current = 0.0
            current += dz
            previous_bottom = bottom[k]
            if current > best[0]:
                best = (current, start, k)
        else:
            current, start = 0.0, -1
            previous_bottom = np.nan
    length, first, last = best
    if first < 0:
        return dict(retained_start_layer=-1, retained_stop_layer=-1,
                    retained_bottom_m=np.nan, retained_top_m=np.nan,
                    retained_length_m=0.0, retained_tau355=0.0)
    active = slice(first, last+1)
    return dict(retained_start_layer=int(first), retained_stop_layer=int(last),
                retained_bottom_m=float(np.nanmin(bottom[active])),
                retained_top_m=float(np.nanmax(top[active])),
                retained_length_m=float(length),
                retained_tau355=float(np.sum(extinction[active] * thickness[active])))

def audit_profile(p, eg, cg):
    seg, _, _, _ = ebd_segments(eg, int(p.aer_index), float(p.top))
    time = np.asarray(cg["time"][:], float) + EPOCH
    j = int(np.argmin(abs(time - p.time)))
    dt = float(time[j] - p.time)
    lat = np.asarray(cg["latitude"][:, j], float)
    lon = np.asarray(cg["longitude"][:, j], float)
    distance_km = 111.2 * np.hypot(lat - p.lat, (lon - p.lon) * np.cos(np.deg2rad(p.lat)))
    i = int(np.argmin(distance_km))
    base = {"profile_id": p.profile_id, "frame_key": p.frame_key, "date": p.date,
            "ebd_segment_count": len(seg), "com_time_offset_s": dt,
            "com_distance_km": float(distance_km[i])}
    if abs(dt) > .2 or distance_km[i] > 1.5:
        return {**base, "alignment_ok": False}
    n = int(cg["number_layers_above_surface"][j])
    z_level = np.asarray(cg["height_level"][:n+1, j], float)
    low, high = np.minimum(z_level[:-1], z_level[1:]), np.maximum(z_level[:-1], z_level[1:])
    overlap = np.zeros(n)
    overlap_bottom = np.full(n, np.nan)
    overlap_top = np.full(n, np.nan)
    for bottom, top, _ in seg:
        bottom_here = np.maximum(low, bottom)
        top_here = np.minimum(high, top)
        width_here = np.maximum(0., top_here - bottom_here)
        overlap += width_here
        hit = width_here > 0
        overlap_bottom[hit] = bottom_here[hit]
        overlap_top[hit] = top_here[hit]
    ext = np.asarray(cg["aerosol_extinction"][1, :n, j], float)
    cls = np.asarray(cg["aerosol_classification"][1, :n, j], int)
    positive = (overlap > 0) & np.isfinite(ext) & (ext > 0) & (ext < 1e30)
    # ACM-CAP mode uses 1..6; composite mode uses 10..15. The COM field
    # metadata lists the latter even when CAP-mode voxels carry the former.
    tropospheric = np.isin(cls, [1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14, 15])
    valid = positive & tropospheric
    retained = retained_segment(valid, overlap, overlap_bottom, overlap_top, ext)
    covered_m = float(np.sum(overlap[valid]))
    target_m = float(np.sum(overlap))
    cloud = np.asarray(cg["cloud_flag"][1, :n, j], int)
    liquid = np.asarray(cg["liquid_water_content"][1, :n, j], float)
    ice = np.asarray(cg["ice_water_content"][1, :n, j], float)
    rain = np.asarray(cg["rain_water_content"][1, :n, j], float)
    cloud_q = np.asarray(cg["cloud_retrieval_quality_status"][1, :n, j], int)
    gas_fields = ["pressure_layer_mean", "pressure_level", "temperature_layer_mean",
                  "temperature_level", "specific_humidity_layer_mean"]
    core = all(good(cg[name][:n+1 if name.endswith("level") else n, j]) for name in gas_fields)
    core &= all(good(cg[f"volume_mixing_ratio_layer_mean_{name}"][:n, j])
                for name in ["CO2", "CH4", "N2O", "O2", "O3"])
    core &= good(z_level) and bool(np.all(np.diff(np.asarray(cg["pressure_level"][:n+1, j], float)) > 0))
    albedo_fields = ["albedo_direct_radiation_surface_visible", "albedo_diffuse_radiation_surface_visible",
                     "albedo_direct_radiation_surface_near_infrared", "albedo_diffuse_radiation_surface_near_infrared"]
    albedo = np.array([cg[name][i, j] for name in albedo_fields], float)
    albedo_ok = bool(good(albedo) and np.all((albedo >= 0) & (albedo <= 1))
                     and int(cg["surface_albedo_quality_status"][i, j]) == 0)
    cloud_inputs_ok = all(good(x) and bool(np.all(x >= 0)) for x in [liquid, ice, rain])
    cloud_q_ok = bool(np.all(np.isin(cloud_q[cloud > 0], [0, 1])))
    com_q = int(cg["quality_status"][1, j])
    aerosol_q = int(cg["aerosol_extinction_quality_status"][1, j])
    return {**base, "alignment_ok": True, "com_cap_quality": com_q,
            "com_aerosol_extinction_quality": aerosol_q,
            "full_gas_grid_ok": bool(core), "surface_albedo_ok": albedo_ok,
            "full_cloud_inputs_ok": cloud_inputs_ok, "cloud_quality_ok": cloud_q_ok,
            "target_overlap_m": target_m, "valid_target_aerosol_overlap_m": covered_m,
            "longest_valid_target_run_m": retained["retained_length_m"],
            "target_coverage_fraction": covered_m / target_m if target_m > 0 else 0.,
            **retained,
            "class6_only_in_target": bool(np.any(positive & (cls == 6)) and not np.any(positive & (cls != 6))),
            "class6_present_in_target": bool(np.any(positive & (cls == 6))),
            "other_tropospheric_present_in_target": bool(np.any(valid & (cls != 6))),
            "unsupported_positive_target_overlap_m": float(np.sum(overlap[positive & ~tropospheric])),
            "full_column_gate": bool(com_q in [0, 1] and aerosol_q == 0 and core
                                     and albedo_ok and cloud_inputs_ok and cloud_q_ok),
            "local_target_300m": bool(retained["retained_length_m"] >= 300.)}
