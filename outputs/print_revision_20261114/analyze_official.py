from pathlib import Path
import json
import numpy as np,pandas as pd
R=Path(__file__).parent;W=R.parent;S=R/'source'
a=pd.read_csv(S/'official_flux_matched.csv');m=pd.read_csv(W/'amt_expanded_integrated_20261102/source/analysis_master.csv')
q=pd.DataFrame([json.loads(p.read_text()) for p in (R/'official_profiles').glob('*.json')]);assert len(q)==5267 and q.status.eq('complete').all()
d=a.merge(q,on='profile_id',validate='one_to_one').merge(m[['profile_id','date_weight','com_baseline','dominant_type','season']],on='profile_id',validate='one_to_one');assert len(d)==5267
factor=d.official_toa_down/d.common_toa_down;assert factor.between(.98,1.02).all()
d['incident_scale']=factor
for loc in ['toa','sfc']:
 for component in ['down','up','net']:d['aligned_'+loc+'_'+component]=d['common_'+loc+'_'+component]*factor
days=np.sort(m.date.unique());boot=np.random.default_rng(20261114).multinomial(len(days),np.ones(len(days))/len(days),2000)
def stat(g,local,official):
 w=g.date_weight.to_numpy();e=(g[local]-g[official]).to_numpy();out=dict(n=len(g),dates=g.date.nunique(),bias=float(np.average(e,weights=w)),rmse=float(np.sqrt(np.average(e*e,weights=w))),mae=float(np.average(abs(e),weights=w)),p10=float(np.quantile(e,.1)),median=float(np.median(e)),p90=float(np.quantile(e,.9)))
 ix=pd.Index(days).get_indexer(g.date);den=np.bincount(ix,weights=w,minlength=len(days));bn=np.bincount(ix,weights=w*e,minlength=len(days));bs=np.bincount(ix,weights=w*e*e,minlength=len(days));dd=boot@den;bb=(boot@bn)/dd;br=np.sqrt((boot@bs)/dd)
 out.update(bias_lo=float(np.quantile(bb,.025)),bias_hi=float(np.quantile(bb,.975)),rmse_lo=float(np.quantile(br,.025)),rmse_hi=float(np.quantile(br,.975)))
 return out
rows=[]
for scope,g in [('all',d),('quality0',d[d.rt_quality==0])]+[(b,g) for b,g in d.groupby('com_baseline')]:
 for label,prefix in [('original_geometry','local'),('common_SZA','common'),('common_incident','aligned')]:
  for loc,comp in [('toa','net'),('toa','up'),('sfc','net')]+([('sfc','down'),('sfc','up')] if prefix!='local' else []):
   rows.append(dict(scope=scope,setting=label,endpoint=loc+'_'+comp,**stat(g,f'{prefix}_{loc}_{comp}',f'official_{loc}_{comp}')))
pd.DataFrame(rows).to_csv(S/'official_comparison_summary.csv',index=False,encoding='utf-8-sig');d.to_csv(S/'official_comparison_columns.csv',index=False,encoding='utf-8-sig')
summary=dict(n=len(d),dates=d.date.nunique(),max_time_error=d.time_error_s.max(),max_distance=d.distance_km.max(),max_height_difference=d.height_error_m.max(),sza_difference=dict(min=float((d.local_sza-d.official_sza).min()),median=float((d.local_sza-d.official_sza).median()),max=float((d.local_sza-d.official_sza).max())),incident_scale=dict(min=factor.min(),median=factor.median(),max=factor.max()),metrics=rows)
(R/'official_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8');print(pd.DataFrame(rows).query("scope=='all'").to_string(index=False))
