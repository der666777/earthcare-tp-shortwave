"""Run the archived statistics in a clean directory, preserving original data."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STAGES = ("analyse", "common", "comparisons", "paired",
          "partition", "replicate", "support", "verify_numerics")


def check(folder, label):
    manifest = ROOT / "docs" / f"statistics-{label}.sha256"
    records = manifest.read_text(encoding="utf-8").splitlines()
    different = []
    for record in records:
        value, name = record.split("  ", 1)
        path = folder / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != value:
            different.append(name)
    if different:
        print(f"{label}: missing or different bytes in {', '.join(different)}")
    else:
        print(f"{label}: all {len(records)} files match the archived SHA-256 digests.")
    return different


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="Folder of 16 archived statistical inputs")
    parser.add_argument("output", type=Path, help="New directory to create")
    args = parser.parse_args()
    if sys.flags.optimize:
        parser.error("Use a Python interpreter without -O.")
    if check(args.inputs, "inputs"):
        parser.error("Expected the archived analysis inputs. For Data S1 use verify.py.")
    if args.output.exists():
        parser.error("Choose a new output directory to avoid overwriting a previous run.")
    work = args.output.resolve()
    (work / "data").mkdir(parents=True)
    for line in (ROOT / "docs/statistics-inputs.sha256").read_text(encoding="utf8").splitlines():
        filename = line.split("  ", 1)[1]
        shutil.copyfile(args.inputs / filename, work / "data" / filename)
    for stage in STAGES:
        shutil.copyfile(ROOT / "tmp" / "dec16_ar" / (stage + ".py"), work / (stage + ".py"))
    cmd = [sys.executable, "-X", "utf8", "replicate.py"]
    subprocess.run(cmd, cwd=work, check=True)
    if check(work / "results", "results"):
        print("Numerical checks passed. Inspect formatting, package versions and floating-point differences.")


if __name__ == "__main__":
    main()
