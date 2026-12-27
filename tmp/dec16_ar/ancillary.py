"""Compute paired flux and heating differences and band optical properties."""
import numpy as np,pandas as pd,json
from pathlib import Path
p=Path(__file__).resolve().parent/'data'
o=Path('outputs')
M=o/'amt_expanded_integrated_20261102/source'
T=o/'q2_literature_v2_run_20261014'
A=pd.read_csv(M/'analysis_master.csv')
c=pd.read_csv(M/'curtain_columns.csv')
c['index']=c.profile_id.str[-4:].astype(int)
assert c['index'].to_list()==list(range(4481,4510)) and c.strict.sum()==21
c[['profile_id','index','strict','target_top_m','target_bottom_m','cloud_top_m','target_tau_visible','cloud_tau_visible','D_fine','sfc_fine','atm_fine','D','D_surface','D_atmosphere']].to_csv(p/'transect.csv',index=False)
print(c[['D_fine','sfc_fine','atm_fine']].agg(['min','max']))
prof=[]
for row in c[c['index'].isin([4492,4499])].itertuples():
    key=row.profile_id
    m=json.loads((T/'M1/profiles'/(key+'.json')).read_text())['precision_results']['L1_s1_c1']
    with np.load(T/'M1/flux_profiles'/(key+'_fine.npz')) as f:
        zz=f['height_level_m'];pp=f['pressure_level_pa']
        u,v=m['flux_on'],m['flux_off']
        df=f[u+'_down']-f[u+'_up']-f[v+'_down']+f[v+'_up']
        h=-9.80665*86400/1004*np.diff(df)/np.diff(pp)
        for j in range(len(h)):
            prof.append(dict(profile_id=key,z_upper=zz[j],z_lower=zz[j+1],df_upper=df[j],df_lower=df[j+1],dH=h[j]))
pd.DataFrame(prof).to_csv(p/'cases.csv',index=False)
coef=np.load(T/'qa/compatible_composition_scenarios.npz')
names=['Dust','Sea salt','Continental pollution','Smoke','Dusty smoke','Dust mixture']
lims=[[2600,3250],[3250,4000],[4000,4650],[4650,5150],[5150,6150],[6150,7700],[7700,8050],[8050,12850],[12850,16000],[16000,22650],[22650,29000],[29000,38000],[38000,50000],[820,2600]]
tab=[]
for i,name in enumerate(names):
    keys=[f'q1.0_nrl2_type{i+1}_{k}' for k in ['ext_ratio','ssa','g']]
    for j,(low,high) in enumerate(lims):
        t,w,g=[coef[key][j] for key in keys]
        tab.append(dict(aerosol=name,band=j+16,lower_cm=low,upper_cm=high,ext355_ratio=t,ssa=w,g=g))
tab=pd.DataFrame(tab);tab.to_csv(p/'optics.csv',index=False)
print(tab[tab.band==25].to_string(index=False))
print('max diff from native g', np.max(abs(A.hydrometeor_tau_visible-A.cloud_tau_visible)))
