"""Recheck the peak counts and the signs of absorption changes in Data S1."""
import csv
from pathlib import Path

with Path(__file__).with_name("strict.csv").open(encoding="utf-8-sig") as stream:
    profiles = list(csv.DictReader(stream))
assert len({p["profile_id"] for p in profiles}) == len(profiles) == 2883
near = [p for p in profiles if int(p["native_sign"]) == 0]
assert len(near) == 82
assert all(float(p["within"]) > 0 and float(p["below"]) < 0 for p in near)
assert sum(float(p["above"]) > 0 for p in near) == 79
inside = sum(p["max_in_layer"] == "True" for p in profiles)
in_bin = sum(6500 <= float(p["max_z_m"]) < 6750 for p in profiles)
assert (inside, in_bin) == (2818, 218)
print(f"Peak in layer: {inside}/2883. Peak in 6.50–6.75 km bin: {in_bin}/2883.")
