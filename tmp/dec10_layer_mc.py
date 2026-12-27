"""Replay the archived uncertainty draws and retain three absorption regions."""
import argparse
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "outputs"
ARCHIVE = OUT / "print_revision_20261114"
RESULTS = OUT / "comment_revision_20261210" / "diagnostics" / "layer_ensemble"
sys.path.insert(0, str(ARCHIVE))
from mc_final_run import E, Prepared


def solve_net(self, aerosol, cloud_factor, offset):
    t, w, g = [np.asfortranarray(x[::-1][None, :, :]) for x in aerosol]
    albedo = [np.array([a + offset]) for a in self.albs]
    up, down, *_ = self.rt.climlab_rrtmg_sw(
        1, self.n, 1, 10, self.p, self.pl, self.t, self.tl, self.st, self.h2o,
        *self.gas, *albedo, self.cos, self.one, 0, float(self.c["irradiance_solar_wm2"]),
        -1, 0, 1, 1, self.cldf, self.ctau * cloud_factor, self.cw, self.cg,
        self.cf, self.z3, self.z3, self.z2, self.z2, t, w, g, self.ecaer,
        self.onesb, self.ones2, self.scalar,
    )
    return down[0, ::-1] - up[0, ::-1]


def evaluate(base, row, factor, draws, shifts):
    bottom = float(row["target_bottom_m"])
    top = float(row["target_top_m"])
    column = E.split(base, bottom, top, factor)
    boundaries = column["height_level_m"]
    upper = np.argmin(abs(boundaries - top))
    lower = np.argmin(abs(boundaries - bottom))
    assert abs(boundaries[upper] - top) < 1e-6 and abs(boundaries[lower] - bottom) < 1e-6
    background, layer, cloud = E.Evaluator(column, row).build("baseline")
    t, s, sg = layer
    w = E.divide(s, t)
    g = E.divide(sg, s)
    prepared = Prepared(column, cloud)
    background_optics = E.optics(background)
    aerosol_nominal = E.optics(tuple(a + b for a, b in zip(background, layer)))
    def interfaces(optics, cloud_scale=1., albedo_offset=0.):
        return solve_net(prepared, optics, cloud_scale, albedo_offset)[[0, upper, lower, -1]]
    nominal = interfaces(aerosol_nominal) - interfaces(background_optics)
    all_interfaces = np.empty((len(draws), 4))
    for index, (load, _, cloud_scale, albedo_offset) in enumerate(draws):
        multiplier = np.exp(shifts[index])
        changed = np.divide(multiplier * w, 1 - w + multiplier * w,
                            out=np.zeros_like(w), where=t > 0)
        tau = t * load
        scattering = tau * changed
        perturbed = E.optics(tuple(a + b for a, b in zip(background, (tau, scattering, scattering * g))))
        all_interfaces[index] = interfaces(perturbed, cloud_scale, albedo_offset) - interfaces(
            background_optics, cloud_scale, albedo_offset)
    assert np.isfinite(all_interfaces).all()
    return all_interfaces, nominal


def replay(task):
    row, check_grid = task
    pid = row["profile_id"]
    destination = RESULTS / (pid + ".npz")
    if destination.exists():
        return pid
    base = E.P.load_column(pid)
    with np.load(ARCHIVE / "mc_profiles" / (pid + ".npz")) as archived:
        factor = int(archived["factor"])
        needed = ["effects", "draws", "ssa_logit_shifts", "baseline"]
        effects, draws, shifts, baseline = [archived[key] for key in needed]
    actual, nominal = evaluate(base, row, factor, draws, shifts)
    endpoints = actual[:, [0, 3]]
    boundary_error = np.max(abs(np.column_stack((endpoints, endpoints[:, 0] - endpoints[:, 1])) - effects))
    baseline_error = np.max(abs(nominal[[0, 3]] - baseline[:2]))
    if boundary_error > 1e-7 or baseline_error > 1e-7:
        raise ValueError((pid, factor, boundary_error, baseline_error))
    layers = -np.diff(actual, axis=1)
    nominal_layers = -np.diff(nominal)
    grid_error = np.nan
    if check_grid:
        finer, _ = evaluate(base, row, 2 * factor, draws, shifts)
        grid_error = np.max(abs(-np.diff(finer, axis=1) - layers))
    np.savez_compressed(destination, layers=layers, nominal_layers=nominal_layers,
                        factor=factor, boundary_error=boundary_error,
                        grid_error=grid_error, baseline_error=baseline_error)
    return pid


def main():
    config = argparse.ArgumentParser()
    config.add_argument("--workers", type=int, default=18)
    config.add_argument("--limit", type=int, default=0)
    options = config.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (OUT / "similar_net_effect_20261112/source/all_columns_with_partitions.csv").open(encoding="utf-8-sig") as source:
        rows = [r for r in csv.DictReader(source) if r["strict"].lower() == "true"]
    with (OUT / "amt_expanded_integrated_20261102/source/analysis_master.csv").open(encoding="utf-8-sig") as source:
        inputs = {r["profile_id"]: r for r in csv.DictReader(source)}
    pairs = {"20250823_06879D_3648", "20250627_06024D_4393"}
    def priority(row):
        dtoa = float(row["D_fine"])
        close = any(abs(dtoa - c) <= .075 for c in [-1, -.5, 0, .5])
        return (not (row["profile_id"] in pairs or float(row["within"]) < 0), not close,
                row["selection_hash"])
    rows.sort(key=priority)
    if options.limit:
        rows = rows[:options.limit]
    tasks = [(inputs[row["profile_id"]], float(row["within"]) < 0 or i % 127 == 0)
             for i, row in enumerate(rows)]
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=options.workers, initializer=E.initialize) as pool:
        for ix, pid in enumerate(pool.map(replay, tasks, chunksize=2), 1):
            if ix == 1 or ix % 50 == 0 or ix == len(tasks):
                print(f"{ix}/{len(tasks)} {time.monotonic() - start:.1f}s last={pid}", flush=True)


if __name__ == "__main__":
    main()

