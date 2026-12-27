"""Check the main profile counts, energy budgets and paired optical experiments."""
import csv
from pathlib import Path
from collections import Counter
import numpy as np

def read(name):
    with Path(__file__).with_name(name+'.csv').open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def col(rows,field):
    return np.array([float(r[field]) for r in rows])

all_rows=read('selection')
rows=read('strict')
assert len(all_rows)==5504 and len(rows)==2883
assert {r['profile_id'] for r in all_rows if r['strict']=='True'}=={r['profile_id'] for r in rows}
w=col(rows,'date_weight')
sign=col(rows,'native_sign')
near=sign==0
assert near.sum()==82
assert sum(r['stable']=='True' for r in rows)==1309
D=col(rows,'D_fine')
above,within,below=(col(rows,k) for k in ('above','within','below'))
assert np.allclose(D-col(rows,'sfc_fine'),col(rows,'atm_fine'),atol=1e-8,rtol=0)
assert np.allclose(above+within+below,col(rows,'atm_fine'),atol=1e-8,rtol=0)
assert np.all(within>0) and (below<0).sum()==2861
assert np.all(within[near]>.1) and np.all(below[near]<0)
assert (above[near]>0).sum()==79
print('Day-weighted TOA effect and shares in percent (cooling, near zero, warming)')
print(np.average(D,weights=w),[100*np.average(sign==i,weights=w) for i in (-1,0,1)])
def median_near(x):
    order=np.argsort(x[near])
    weights=w[near][order]
    return x[near][order][np.searchsorted(weights.cumsum(),weights.sum()/2)]
offsets=[median_near(-100*y/within) for y in [below,above+below]]
print('Offsets in percent',offsets)
assert np.allclose(offsets,[14.8,13.4],atol=.05)
prof=read('strict_vertical_profiles')
peak=max((r for r in prof if r['variable']=='delta_heat'),key=lambda r:float(r['mean']))
print('Peak of mean heating change',peak)
assert float(peak['height_km'])==6.625 and round(float(peak['mean']),3)==.118
pert=read('strict_optical_perturbations')
for state,expected in [('L0.5_s1_c1',[0,82,0]),('L2_s1_c1',[27,40,15]),('L1_s0.8_c1',[68,14,0]),('L1_s1.2_c1',[0,13,69])]:
    counts=Counter(r['trial_sign'] for r in pert if r['native_sign']=='0' and r['state']==state)
    result=[counts[str(k)] for k in (-1,0,1)]
    print('Baseline near-zero profiles by perturbed class', state, result)
    assert result==expected
print('Budget and classification checks passed')

