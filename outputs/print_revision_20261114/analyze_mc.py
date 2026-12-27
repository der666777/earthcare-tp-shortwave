from pathlib import Path
import sys,json,hashlib
import numpy as np,pandas as pd
R=Path(__file__).parent;W=R.parent;S=R/'source'
a=pd.read_csv(W/'amt_expanded_integrated_20261102/source/analysis_master.csv');assert len(a)==5504
files={p.stem:p for p in (R/'mc_profiles').glob('*.npz')};assert set(files)==set(a.profile_id),'Full cohort must finish before formal analysis'
rows=[]
for r in a.itertuples():
 x=np.load(files[r.profile_id]);v=x['effects'];assert v.shape==(200,3) and np.isfinite(v).all();assert np.max(abs(v[:,0]-v[:,1]-v[:,2]))<1e-8
 assert 'history' in x.files and 'ssa_logit_shifts' in x.files,'Exploratory outputs must not enter the final cohort'
 hist=json.loads(str(x['history']));assert hist[-1]['effect_grid_error']<=.05 and hist[-1]['baseline_reference_error']<=.05
 qs=np.quantile(v[:,0],[.025,.5,.975]);sg=1 if qs[0]>.10 else -1 if qs[2]<-.10 else 0
 q100=np.quantile(v[:100,0],[.025,.975]);sg100=1 if q100[0]>.10 else -1 if q100[1]<-.10 else 0
 row=dict(profile_id=r.profile_id,date=r.date,date_weight=r.date_weight,D_fine=r.D_fine,baseline_sign=r.native_sign,mc_sign=sg,mc_sign100=sg100,q025=qs[0],median=qs[1],q975=qs[2],interval_width=qs[2]-qs[0],p_warm=float(np.mean(v[:,0]>.05)),p_cool=float(np.mean(v[:,0]<-.05)),max_grid_error=hist[-1]['effect_grid_error'],baseline_reference_error=hist[-1]['baseline_reference_error'],factor=int(x['factor']),nlay=int(x['nlay']),ssa_draw_mean_shift=float(x['draws'][:,1].mean()),ssa_draw_sd=float(x['draws'][:,1].std()),seconds=float(x['seconds']))
 for loc,i in [('sfc',1),('atm',2)]:
  lo,md,hi=np.quantile(v[:,i],[.025,.5,.975]);row.update({f'{loc}_q025':lo,f'{loc}_median':md,f'{loc}_q975':hi})
 rows.append(row)
d=pd.DataFrame(rows);d.to_csv(S/'mc_columns.csv',index=False,encoding='utf-8-sig');dates=np.sort(a.date.unique());idx=pd.Index(dates).get_indexer(d.date);w=d.date_weight.to_numpy()
draws=np.random.default_rng(20261114).multinomial(len(dates),np.ones(len(dates))/len(dates),2000)
den=np.bincount(idx,weights=w,minlength=len(dates));bd=draws@den
rates=[]
for sg,label in [(-1,'stable_cooling'),(0,'unresolved'),(1,'stable_warming')]:
 use=d.mc_sign.eq(sg).to_numpy();num=np.bincount(idx,weights=w*use,minlength=len(dates));bs=(draws@num)/bd
 rates.append(dict(mc_sign=sg,label=label,n=int(use.sum()),dates=d.loc[use,'date'].nunique(),percentage=100*w[use].sum()/w.sum(),lo=100*np.quantile(bs,.025),hi=100*np.quantile(bs,.975)))
trans=[]
for bg in [-1,0,1]:
 g=d[d.baseline_sign.eq(bg)]
 for sg in [-1,0,1]:
  z=g[g.mc_sign.eq(sg)];trans.append(dict(baseline_sign=bg,mc_sign=sg,n=len(z),dates=z.date.nunique(),conditional_pct=100*z.date_weight.sum()/g.date_weight.sum(),overall_pct=100*z.date_weight.sum()))
pd.DataFrame(trans).to_csv(S/'mc_transition.csv',index=False);pd.DataFrame(rates).to_csv(S/'mc_rates.csv',index=False)
convergence=[]
for sg in [-1,0,1]:
 p100=100*d.loc[d.mc_sign100.eq(sg),'date_weight'].sum();p200=100*d.loc[d.mc_sign.eq(sg),'date_weight'].sum();convergence.append(dict(sign=sg,percent100=p100,percent200=p200,change_percentage_points=p200-p100))
summary=dict(columns=len(d),dates=len(dates),draws_per_column=200,realizations=len(d)*200,native_solves='At least 4 per realization across two grids; extra refinement preserved per column',rates=rates,transition=trans,first100_vs200=convergence,changed_100_200_n=int(d.mc_sign.ne(d.mc_sign100).sum()),changed_100_200_weight_pct=100*d.loc[d.mc_sign.ne(d.mc_sign100),'date_weight'].sum(),max_grid_error=d.max_grid_error.max(),max_baseline_reference_error=d.baseline_reference_error.max(),refinement_counts=d.factor.value_counts().to_dict(),source_sha256=hashlib.sha256((W/'amt_expanded_integrated_20261102/source/analysis_master.csv').read_bytes()).hexdigest(),ensemble_manifest=json.loads((R/'mc_final_manifest.json').read_text()))
summary['final_numerical_protocol']=json.loads((R/'numerical_protocol_update.json').read_text())
summary['native_solver_calls']=sum(2+(2+2*200)*(1+len(json.loads(str(np.load(files[p])['history'])))) for p in files)
(R/'mc_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps({k:summary[k] for k in ['columns','draws_per_column','rates','first100_vs200','max_grid_error','refinement_counts']},ensure_ascii=False,indent=2))
