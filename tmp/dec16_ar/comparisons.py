"""Recalculate boundary-flux and particle-only solver comparisons."""
from common import *
a=pd.read_csv(s/'acm_rt.csv')
assert a.profile_id.nunique()==5267
assert np.max(abs(a.official_toa_down/a.common_toa_down-a.incident_scale))<1e-8
m=[]
for key,flt in [('Original',a),('Common SZA',a),('Both',a),('Both, quality 0',a[a.rt_quality==0])]:
    label={'Original':'local','Common SZA':'common'}.get(key,'aligned')
    row={'setup':key,'n':len(flt),'days':flt.date.nunique()}
    for h in ['toa','sfc']:
        dy=flt[f'{label}_{h}_net']-flt[f'official_{h}_net']
        row[h+'_bias']=mw(flt,dy)
        row[h+'_rmsd']=np.sqrt(mw(flt,dy**2))
        assert max(abs(flt[f'aligned_{h}_net']-flt[f'common_{h}_net']*flt.incident_scale))<1e-7
    m.append(row)
print(put(m,'acm_comparison').round(3))
v=pd.read_csv(s/'solver.csv')
rows=[]
for ch,g in v.groupby('channel'):
    for k in ('model_difference_wm2','stream_difference_wm2','regularization_difference_wm2'):
        d=g.pivot(index='profile_id',columns='state',values=k)
        y=d.full-d.removed
        assert len(y)==18 and y.notna().all()
        rows.append(dict(quantity=ch,comparison=k,n=len(y),bias=y.mean(),rmsd=np.sqrt(np.mean(y*y)),maxabs=y.abs().max()))
print(put(rows,'solver_comparison').to_string(index=False))
p=pd.read_csv(s/'bma_points.csv')
assert len(p)==2412
y=p.upward_residual_wm2
d=p.date
print(put([dict(n=len(p),days=d.nunique(),bias=y.groupby(d).mean().mean(),rmsd=np.sqrt((y**2).groupby(d).mean().mean()))],'bma_point'))
