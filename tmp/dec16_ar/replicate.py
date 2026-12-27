"""Recompute the shortwave diagnostics and check the numerical results."""
from pathlib import Path
import subprocess,sys,os
root=Path(__file__).resolve().parent
env=os.environ.copy()
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    env[key]="1"
env["PYTHONIOENCODING"]="utf-8"
env["PYTHONDONTWRITEBYTECODE"]="1"
if sys.flags.optimize:
    raise SystemExit("Use the standard Python interpreter without -O so numerical checks remain enabled.")
if sys.argv[1:] not in ([],["--tables-only"]):
    raise SystemExit("Usage: python replicate.py [--tables-only]")
steps=['analyse','support','paired','partition','comparisons','verify_numerics']
for name in steps:
    print('\n*** '+name+'.py ***',flush=True)
    subprocess.run([sys.executable,str(root/(name+'.py'))],cwd=root,env=env,check=True)
print('Completed all requested steps.')
