"""Persistent isolated DISORT worker for the locally installed SciPy runtime."""
from pathlib import Path
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import sys,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'outputs/public_model_sensitivity_20260926/validation_v2/dependencies'))
from PythonicDISORT import pydisort
def solve(a):
    compact=np.array(a['compact']).reshape(-1,3);mu=a['mu'];ad=a['ad'];af=a['af'];n=a['n']
    if not len(compact):return [ad,ad,1.,1.]
    tt,ww,gg=compact.T
    # Near-conservative eigenvalues approach zero and the installed analytical
    # eigensolver may produce negative round-off eigenvalues at high stream
    # order. Use explicitly audited absorption regularization, and compare a
    # tenfold epsilon perturbation in the driver; no production optics change.
    eps=a.get('eps',1e-8)
    ww=np.where(ww>=1-1e-8,1-eps,ww)
    # The API invokes this separately for the single direct-beam angle and
    # diffuse quadrature. Match distinct native direct/diffuse albedos.
    def brdf(m,mprime):return np.full((len(m),len(mprime)),ad if len(mprime)==1 else af)
    depths=np.cumsum(tt)
    _,up,down,*_=pydisort(depths,ww,n,gg[:,None]**np.arange(n+1),mu,1/mu,0,only_flux=True,f_arr=gg**n,BDRF_Fourier_modes=[brdf])
    # Reuse the exact cumulative endpoint to avoid a float-rounding mismatch
    # between sum and cumsum triggering the solver's strict interval check.
    loc=np.array([0.,depths[-1]]);u=np.array(up(loc));d=np.sum(down(loc),axis=0)
    result=np.r_[u,d]
    if not np.isfinite(result).all():raise FloatingPointError('Nonfinite independent reference flux')
    return result.tolist()
for line in sys.stdin:
    try:answer={'flux':solve(json.loads(line))}
    except Exception as e:answer={'error':repr(e)}
    print(json.dumps(answer),flush=True)
