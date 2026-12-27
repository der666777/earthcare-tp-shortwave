"""Verify experimental results from a Data S1 ZIP or an extracted Data S1 folder."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
INPUTS = ("selection.csv", "strict.csv", "ssa_profiles.csv", "convergence.csv",
          "ensemble.npz", "strict_optical_perturbations.csv", "strict_vertical_profiles.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Data_S1.zip or its extracted folder")
    src = parser.parse_args().data.resolve()
    if sys.flags.optimize:
        parser.error("Run without -O so all checks run.")
    with TemporaryDirectory() as temp:
        work = Path(temp)
        if src.is_dir():
            for name in INPUTS:
                shutil.copyfile(src / name, work / name)
        else:
            with ZipFile(src) as archive:
                for name in INPUTS:
                    matches = [p for p in archive.namelist() if p.split("/")[-1] == name]
                    if len(matches) != 1:
                        parser.error(f"Expected exactly one {name} in Data S1")
                    with archive.open(matches[0]) as inp, (work / name).open("wb") as out:
                        shutil.copyfileobj(inp, out)
        for name in ("verify_budget.py", "verify_results.py", "verify_peaks.py"):
            shutil.copyfile(ROOT / "checks" / name, work / name)
            subprocess.run([sys.executable, "-I", "-X", "utf8", name], cwd=work, check=True)
    print("Data S1 checks complete.")


if __name__ == "__main__":
    main()
