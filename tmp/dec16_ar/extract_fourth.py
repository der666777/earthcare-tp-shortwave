"""Read an additional archived member of the existing optical decomposition. No forward calculation."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, json
p=Path(__file__).resolve().parent
x=pd.read_csv(p/'data/profiles.csv')
mapping=pd.read_csv('outputs/amt_latitude_height_20261103/source_provenance.csv')
x=x.merge(mapping[['profile_id','source_json']],on='profile_id',validate='1:1')
assert len(x)==2883
def proc(r):
    d=Path('outputs/q2_literature_v2_run_20261014')/('repairs/M1' if 'repairs' in r.source_json else 'M1')
    j=json.loads((d/'profiles'/(r.profile_id+'.json')).read_text())
    c=j['precision_results']
    rec=c['pure_c0']
    on,off=rec['flux_on'],rec['flux_off']
    assert off==c['L1_s1_c0']['flux_off']
    key=r.profile_id
    with np.load(d/'flux_profiles'/(key+'_fine.npz')) as f:
        zs=f['height_level_m']
        i=[0,np.argmin(abs(zs-r.target_top_m)),np.argmin(abs(zs-r.target_bottom_m)),-1]
        assert max(abs(zs[i[1:3]]-[r.target_top_m,r.target_bottom_m]))<1e-6
        dn=(f[on+'_down']-f[off+'_down'])[i]
        up=(f[on+'_up']-f[off+'_up'])[i]
        ff=dn-up
        assert abs(ff[0]-rec['toa_D'])<1e-7 and abs(ff[-1]-rec['sfc_D'])<1e-7
        return dict(profile_id=key,toa=ff[0],surface=ff[-1],above=ff[0]-ff[1],within=ff[1]-ff[2],below=ff[2]-ff[3],down_base=dn[2],up_base=up[2],down_top=dn[1],up_top=up[1])
res=[]
with ThreadPoolExecutor(max_workers=4) as ex:
    for y in ex.map(proc,x.itertuples(index=False)):
        res.append(y)
        if len(res)%500==0:print(len(res),flush=True)
pd.DataFrame(res).to_csv(p/'data/pure_no_hydrometeors.csv',index=False)
print('verified four original optical states',len(res))