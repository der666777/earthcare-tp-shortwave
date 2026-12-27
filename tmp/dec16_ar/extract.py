"""Postprocess paired archived fluxes. No radiative transfer is run.
Run from the root containing outputs and tmp. The reduced records can be used on their own.
"""
import numpy as np, pandas as pd, json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
P=Path(__file__).resolve().parent
save=P/'data'
save.mkdir(exist_ok=True)
S=Path("tmp/nov19_strict_vertical/data")
M=Path("outputs/amt_expanded_integrated_20261102/source")
D=Path("outputs/comment_revision_20261210/diagnostics")
A=Path("outputs/amt_latitude_height_20261103/source_provenance.csv")
T=Path("outputs/q2_literature_v2_run_20261014")
master=pd.read_csv(M/'analysis_master.csv')
g=pd.read_csv(S/'strict_columns.csv')
assert set(g.profile_id)==set(master.query('strict').profile_id)
readcols=['profile_id','target_layers','dominant_type','target_g_visible','hydrometeor_top_m','cloud_tau_visible','solar_zenith_deg','latitude_deg','longitude_deg','surface_albedo_mean4','cloud_top_m']
g=g.merge(master[readcols],on='profile_id',validate='1:1').merge(pd.read_csv(A)[['profile_id','source_json','source_npz','flux_on','flux_off']],on='profile_id',validate='1:1')
assert len(g)==2883
gm=9.80665*86400/1004
def process(r):
    # Both central states on the two numerical grids are archived with identical geophysical inputs.
    root=T/('repairs/M1' if 'repairs' in r.source_json else 'M1')
    j=json.loads((root/'profiles'/(r.profile_id+'.json')).read_text())
    assert j['profile_id']==r.profile_id
    o=dict(profile_id=r.profile_id)
    b,t=r.target_bottom_m,r.target_top_m
    for grid,which,lab in [('coarse','results','coarse'),('fine','precision_results','base')]:
        path=root/'flux_profiles'/(r.profile_id+'_'+grid+'.npz')
        with np.load(path,allow_pickle=False) as f:
            z=f['height_level_m'][::-1]
            p=f['pressure_level_pa'][::-1]
            assert np.all(np.diff(z)>0)
            idx=[0,np.argmin(abs(z-b)),np.argmin(abs(z-t)),-1]
            assert np.max(abs(z[idx[1:3]]-[b,t]))<1e-6
            states={lab:'L1_s1_c1'}
            if grid=='fine':
                states.update(pure='pure_c1',weak='L1_s0.8_c1',strong='L1_s1.2_c1',clear='L1_s1_c0',half='L0.5_s1_c1',double='L2_s1_c1')
            memo={}
            def value(key):
                if key not in memo:memo[key]=f[key][::-1]
                return memo[key]
            for test,key in states.items():
                rec=j[which][key]
                on,off=rec['flux_on'],rec['flux_off']
                if grid=='fine' and test=='base':assert (on,off)==(r.flux_on,r.flux_off)
                dd=value(on+'_down')-value(off+'_down')
                du=value(on+'_up')-value(off+'_up')
                df=dd-du
                h=df[idx]
                assert abs(h[-1]-rec['toa_D'])<1e-6 and abs(h[0]-rec['sfc_D'])<1e-6
                if test in ('coarse','base'):
                    assert abs(h[-1]-(r.D if test=='coarse' else r.D_fine))<1e-7
                for k,v in dict(toa=h[-1],surface=h[0],above=h[-1]-h[2],within=h[2]-h[1],below=h[1]-h[0],down_base=dd[idx[1]],up_base=du[idx[1]],up_top=du[idx[2]],down_top=dd[idx[2]]).items():
                    o[test+'_'+k]=v
                if test not in ('base','coarse'):continue
                def heat(edges):
                    dp=-np.diff(np.interp(edges,z,p))
                    valid=(edges[:-1]>=z[0]) & (edges[1:]<=z[-1])
                    assert (dp[valid]>0).all()
                    da=np.diff(np.interp(edges,z,df))
                    out=np.divide(gm*da,dp,where=valid,out=np.full(len(dp),np.nan))
                    return out,dp
                for nb in ([10] if grid=='coarse' else [5,10,20]):
                    hi,dp=heat(np.linspace(b,t,nb+1))
                    assert abs(np.sum(hi*dp)/gm-(h[2]-h[1]))<1e-8
                    for k,a in enumerate(hi):
                        o[f'{test}_eta{nb}_{k:02}']=a
                        if test=='base' and nb==10:o[f'dp_{k:02}']=dp[k]
                if grid=='fine':
                    for name,bins in [('above',t+np.arange(0,1001,250)),('below',b+np.arange(-1000,1,250))]:
                        hi,dp=heat(bins)
                        for k,a in enumerate(hi):o[f'{name}_H{k}']=a
                    hfix,_=heat(np.arange(2000,16001,250))
                    k=int(np.nanargmax(hfix))
                    o['max_z_m']=2125+250*k
                    o['max_H']=hfix[k]
                    o['max_in_layer']=b<=o['max_z_m']<=t
                    o['base_factor']=j['precision_factor']
    return o
if __name__=='__main__':
    res=[]
    with ThreadPoolExecutor(max_workers=4) as ex:
        for row in ex.map(process,g.itertuples(index=False)):
            res.append(row)
            if len(res)%400==0:print(len(res),flush=True)
    x=g.drop(columns=['source_json','source_npz','flux_on','flux_off']).merge(pd.DataFrame(res),on='profile_id',validate='1:1')
    for v in ['above','within','below']:
        print(v,np.max(abs(x[v]-x['base_'+v])))
        assert abs(x[v]-x['base_'+v]).max()<1e-7
    x.to_csv(save/'profiles.csv',index=False)
    print('success',len(x))