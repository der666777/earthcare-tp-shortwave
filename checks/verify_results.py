"""Recompute the principal SSA and Monte Carlo statistics with NumPy."""
import csv
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
def rows(file):
    with (root/file).open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))
x=rows("ssa_profiles.csv")
def column(k): return np.array([float(r[k]) for r in x])
a=np.load(root/"ensemble.npz",allow_pickle=False)
assert list(a["profile_id"])==[r["profile_id"] for r in x]
w=a["weight"]
near=a["bin_center"]==0
assert len(w)==279 and sum(near)==82
def median(v,mask):
    v,w0=v[mask],w[mask]
    ix=np.argsort(v,kind="stable")
    cs=np.cumsum(w0[ix])
    return v[ix[np.searchsorted(cs,cs[-1]/2)]]
same=near & (column("base_ssa")<=.98)
for k in ("minus","base","plus"):
    same &= column(k+"_within")>.1
assert sum(same)==79
assert (column("base_ssa")>.98).sum()==36
for k,goal in zip(("minus","base","plus"),(-.02,0.,.02)):
    assert np.allclose(column(k+"_ssa"),np.minimum(1.,column("base_ssa")+goal),atol=1e-10,rtol=0)
    z=column(k+"_within")
    b=column(k+"_below")
    desc=column(k+"_class")[near].astype(int)
    print(k,"N(cooling, unresolved, warming)",np.bincount(desc+1,minlength=3),"paired below (%)",median(-100*b/z,same))
toa,above,inside,below=a["delta"].transpose(2,0,1)
assert inside.shape==(279,1000)
ratios=[]
for j in range(1000):
    ok=near & (inside[:,j]>.1)
    ratios.append([median(-100*v[:,j]/inside[:,j],ok) for v in (below,above+below)])
ratios=np.array(ratios)
for n in (200,500,1000):
    i,b=inside[:,:n],below[:,:n]
    above0=np.quantile(i,.025,axis=1)>0
    below0=np.quantile(b,.975,axis=1)<0
    print(n,"signs (in-layer positive, below negative, both)",above0.sum(),below0.sum(),(above0 & below0).sum())
    assert (above0 & below0)[near].all()
    for j,kind in enumerate(("fraction","netfrac")):
        got=np.quantile(ratios[:n,j],[.025,.5,.975])
        ref=next(r for r in rows("convergence.csv") if int(r["N"])==n and r["metric"]==kind)
        assert np.allclose(got,[float(ref[k]) for k in ("lo","median","hi")],atol=1e-7,rtol=0)
        print(n,kind,got)
    lo,m,hi=np.quantile(i,[.1,.5,.9],axis=1)
    counts=[]
    z=column("base_within")
    for center in (-1.,-.5,0.,.5):
        subset=a["bin_center"]==center
        dev=z-median(z,subset)
        counts.append(int(np.sum(subset & (((lo-m+dev)>0)|((hi-m+dev)<0)))))
    print("Deviation counts",counts)
assert counts==[16,36,35,4]
print("Checks passed")
