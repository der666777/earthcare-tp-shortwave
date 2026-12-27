import pandas as pd,numpy as np,h5py
p=pd.read_csv('../outputs/print_revision_20261114/source/official_comparison_columns.csv')
p=p[p.matched==True].merge(pd.read_csv('ar_v2/up.csv')[['profile_id']]).merge(pd.read_csv('../tmp/dec16_ar/data/profiles.csv')[['profile_id','target_top_m','target_bottom_m']])
out=[]
for fn,g in p.groupby('official_path'):
 with h5py.File(fn) as f:
  h=f['ScienceData']
  for r in g.itertuples():
   i=int(r.rt_index)
   lev=h['height_levels'][i,:].astype(float)
   ok=np.where(np.isfinite(lev)&(abs(lev)<1e6))[0]
   z=lev[ok]; assert ok[0]==0 and np.all(np.diff(z)<0)
   z=z[:int((abs(h['flux_up_solar_1d_all_sky'][0,i,:])<1e6).sum())];assert z.min()<r.target_bottom_m and z.max()>r.target_top_m
   a={'profile_id':r.profile_id,'nlev':len(z)}
   for mode in ['all_sky','clear_sky','pristine_sky']:
    hr=h['heating_rate_solar_1d_'+mode][0,i,:len(z)-1]
    u,d=[h['flux_'+k+'_solar_1d_'+mode][0,i,:len(z)].astype(float) for k in ('up','down')]
    if not np.max(abs(np.r_[hr,u,d]))<1e6:print(r.profile_id,mode,len(z),z[-5:],(abs(hr)<1e6).sum(),(abs(u)<1e6).sum(),(abs(d)<1e6).sum());continue
    y=np.interp([r.target_bottom_m,r.target_top_m],z[::-1],(d-u)[::-1]);a[mode+'_in']=y[1]-y[0]
    a[mode+'_toa_net']=d[0]-u[0]
   out.append(a)
w=pd.DataFrame(out);w.to_csv('ar_v2/scenarios.csv',index=False)
print(len(w),w.nlev.min(),w.nlev.max())
print(w[w.profile_id.str.contains('20250627_06136D_4393|20250823_07023D_3648')].to_string(index=False))




