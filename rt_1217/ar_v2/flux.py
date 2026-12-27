from pathlib import Path
import numpy as np,pandas as pd
z=pd.read_csv('../tmp/dec16_ar/data/profiles.csv').query('native_sign==0').merge(pd.read_csv('../outputs/amt_latitude_height_20261103/source_provenance.csv'),on='profile_id')
def run(r):
 with np.load(r.source_npz) as a:
  j=np.argmin(abs(a['height_level_m']-r.target_top_m))
  assert abs(a['height_level_m'][j]-r.target_top_m)<.001
  up,down=[a[r.flux_on+'_'+k]-a[r.flux_off+'_'+k] for k in ('up','down')]
  return up[0],up[j],down[0],down[j],up[j]-up[0],down[0]-down[j]
z[['u0','ut','d0','dt','up','down']]=[run(r) for r in z.itertuples()]
print('closure',abs(z.up+z.down-z.above).max())
z[['profile_id','date_weight','u0','ut','d0','dt','up','down','above']].to_csv('ar_v2/up.csv',index=False)
for g in [z,z[z.above>0]]:
 print(len(g))
 for k in ['u0','ut','d0','dt','up','down','above']:
  print(k,(g[k]>0).sum(), np.average(g[k],weights=g.date_weight),abs(g[k]).max())
 print('larger',sum(g.up>abs(g.down)))

