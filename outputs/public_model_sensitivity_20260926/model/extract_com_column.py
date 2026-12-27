"""Column extraction adapted from prepare_acm_com_bulk_inputs.py; reuse an open group."""
import numpy as np

def extract(g, p):
    if list(np.asarray(g["atmosphere_classification"])) != [0, 1]:
        raise ValueError("Unexpected atmosphere order")
    time = np.asarray(g["time"][:]) + 946684800
    j = int(np.argmin(abs(time - p.profile_unix_s)))
    if abs(time[j] - p.profile_unix_s) > .2:
        raise ValueError("ACM-COM time mismatch")
    nlay = int(g["number_layers_above_surface"][j])
    lat = np.asarray(g["latitude"][:, j], float)
    lon = np.asarray(g["longitude"][:, j], float)
    distance = (lat - p.latitude)**2 + ((lon - p.longitude) * np.cos(np.deg2rad(p.latitude)))**2
    i = int(np.argmin(distance))
    if np.sqrt(distance[i]) > .02:
        raise ValueError("ACM-COM across-track mismatch")
    if int(g["quality_status"][1, j]) not in [0, 1]:
        raise ValueError("ACM-COM ACM-CAP quality invalid")
    if int(g["surface_albedo_quality_status"][i, j]) != 0:
        raise ValueError("ACM-COM surface albedo invalid")
    arr = {"pressure_layer_pa": g["pressure_layer_mean"][:nlay, j],
           "pressure_level_pa": g["pressure_level"][:nlay+1, j],
           "temperature_layer_k": g["temperature_layer_mean"][:nlay, j],
           "temperature_level_k": g["temperature_level"][:nlay+1, j],
           "specific_humidity": g["specific_humidity_layer_mean"][:nlay, j],
           "height_layer_m": g["height_layer"][:nlay, j],
           "height_level_m": g["height_level"][:nlay+1, j],
           "surface_temperature_k": np.array(g["surface_temperature"][i, j]),
           "irradiance_solar_wm2": np.array(g["irradiance_solar"][0]),
           "solar_zenith_deg": np.array(p.solar_zenith_deg),
           "surface_albedo_classification": np.array(g["surface_albedo_classification"][i, j]),
           "albedo_vis_direct": np.array(g["albedo_direct_radiation_surface_visible"][i, j]),
           "albedo_vis_diffuse": np.array(g["albedo_diffuse_radiation_surface_visible"][i, j]),
           "albedo_nir_direct": np.array(g["albedo_direct_radiation_surface_near_infrared"][i, j]),
           "albedo_nir_diffuse": np.array(g["albedo_diffuse_radiation_surface_near_infrared"][i, j]),
           "aerosol_extinction_per_m": g["aerosol_extinction"][1, :nlay, j],
           "aerosol_classification": g["aerosol_classification"][1, :nlay, j],
           "cloud_flag": g["cloud_flag"][1, :nlay, j],
           "cloud_retrieval_quality_status": g["cloud_retrieval_quality_status"][1, :nlay, j],
           "aerosol_extinction_quality_status": np.array(g["aerosol_extinction_quality_status"][1, j]),
           "liquid_water_content_kgm3": g["liquid_water_content"][1, :nlay, j],
           "liquid_effective_radius_m": g["liquid_effective_radius"][1, :nlay, j],
           "ice_water_content_kgm3": g["ice_water_content"][1, :nlay, j],
           "ice_effective_radius_m": g["ice_effective_radius"][1, :nlay, j],
           "rain_water_content_kgm3": g["rain_water_content"][1, :nlay, j],
           "rain_rate_kgm2s": g["rain_rate"][1, :nlay, j]}
    for species in ["CO2", "CH4", "N2O", "O2", "O3"]:
        arr[species.lower() + "_vmr"] = g[f"volume_mixing_ratio_layer_mean_{species}"][:nlay, j]
    core = ["pressure_layer_pa", "pressure_level_pa", "temperature_layer_k",
            "temperature_level_k", "specific_humidity", "co2_vmr", "ch4_vmr",
            "n2o_vmr", "o2_vmr", "o3_vmr"]
    if not all(np.all(np.isfinite(arr[k])) and np.all(np.abs(arr[k]) < 1e30) for k in core):
        raise ValueError("Missing core gas input")
    if not np.all(np.diff(arr["pressure_level_pa"][:nlay+1]) > 0):
        raise ValueError("Pressure grid not ordered")
    if not all(np.isfinite(arr[k]) and 0 <= arr[k] <= 1 for k in
               ["albedo_vis_direct", "albedo_vis_diffuse", "albedo_nir_direct", "albedo_nir_diffuse"]):
        raise ValueError("Invalid surface albedo")
    return arr, j, i, nlay
