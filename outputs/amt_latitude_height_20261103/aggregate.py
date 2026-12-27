"""All 5504 columns: paired shortwave net-flux difference, latitude x altitude.
Cell estimator: average within date, then equal average over available dates.
Each column contributes only to fully covered height bins. No geographic interpolation.
"""
from pathlib import Path
import json
O=Path(__file__).parent
import numpy as np,pandas as pd
S=O.parent/'amt_expanded_integrated_20261102/source/analysis_master.csv';t=pd.read_csv(S);assert len(t)==5504 and t.profile_id.is_unique
R=O.parent/'q2_literature_v2_run_20261014';lat_edges=np.arange(26.,41.,1.);z_edges=np.arange(0.,20.01,.5);dates=sorted(t.date.unique());di={d:i for i,d in enumerate(dates)}
values=np.full((len(t),len(z_edges)-1),np.nan);provenance=[]
for idx,row in enumerate(t.itertuples(index=False)):
 root=R/'M1';jp=root/'profiles'/f'{row.profile_id}.json'
 if not jp.exists() or json.loads(jp.read_text())['status']!='complete':root=R/'repairs/M1';jp=root/'profiles'/f'{row.profile_id}.json'
 j=json.loads(jp.read_text());assert j['status']=='complete';rec=j['precision_results']['L1_s1_c1'];fp=root/'flux_profiles'/f'{row.profile_id}_fine.npz'
 with np.load(fp) as f:
  net=(f[rec['flux_on']+'_down']-f[rec['flux_on']+'_up'])-(f[rec['flux_off']+'_down']-f[rec['flux_off']+'_up']);height=f['height_level_m']/1000
 assert np.isfinite(net).all() and (np.diff(height)<0).all()
 err=abs(net[0]-row.D_fine);assert err<1e-8,(row.profile_id,err)
 # Exact integral of the piecewise-linear interface flux over a complete height bin.
 z=height[::-1];y=net[::-1];dz=np.diff(z);slope=np.diff(y)/dz;integ=np.r_[0,np.cumsum((y[:-1]+y[1:])*.5*dz)]
 ii=np.clip(np.searchsorted(z,z_edges,side='right')-1,0,len(z)-2);delta=z_edges-z[ii];F=integ[ii]+y[ii]*delta+.5*slope[ii]*delta**2
 good=(z_edges[:-1]>=z[0]-1e-9)&(z_edges[1:]<=z[-1]+1e-9)
 values[idx,good]=(np.diff(F)/np.diff(z_edges))[good]
 provenance.append({'profile_id':row.profile_id,'date':row.date,'latitude_deg':row.latitude_deg,'source_json':str(jp),'source_npz':str(fp),'flux_on':rec['flux_on'],'flux_off':rec['flux_off'],'toa_error':err,'min_height_km':z[0],'max_height_km':z[-1],'covered_height_bins':int(good.sum())})
 if (idx+1)%500==0:print(f'{idx+1}/5504',flush=True)
np.savez_compressed(O/'column_height_bin_means.npz',values=values,profile_id=t.profile_id.to_numpy(dtype=str),lat_edges=lat_edges,z_edges=z_edges)
pd.DataFrame(provenance).to_csv(O/'source_provenance.csv',index=False)
lat_idx=np.searchsorted(lat_edges,t.latitude_deg,side='right')-1;assert ((lat_idx>=0)&(lat_idx<len(lat_edges)-1)).all()
rows=[]
for k in range(len(lat_edges)-1):
 select=np.where(lat_idx==k)[0];v=values[select];day=t.date.to_numpy()[select]
 for h in range(len(z_edges)-1):
  good=np.isfinite(v[:,h]);n=int(good.sum());daymeans=[float(v[(day==d)&good,h].mean()) for d in np.unique(day[good])];nd=len(daymeans)
  rows.append({'lat_left':lat_edges[k],'lat_right':lat_edges[k+1],'height_bottom_km':z_edges[h],'height_top_km':z_edges[h+1],'n_columns':n,'n_dates':nd,'date_balanced_mean_Wm2':np.mean(daymeans)if nd else np.nan,'column_mean_Wm2':np.mean(v[good,h])if n else np.nan,'display_supported':n>=30 and nd>=10})
b=pd.DataFrame(rows);b.to_csv(O/'latitude_height_statistics.csv',index=False)
assert sum(len(np.where(lat_idx==k)[0]) for k in range(14))==5504
qa={'n_input_columns':len(t),'n_read_columns':len(provenance),'n_dates':len(dates),'latitude_range':[t.latitude_deg.min(),t.latitude_deg.max()],'latitude_bin_width_deg':1,'height_bin_width_km':.5,'height_bin_range_km':[0,20],'max_toa_error_Wm2':max(p['toa_error']for p in provenance),'supported_cells':int(b.display_supported.sum()),'nonempty_cells':int((b.n_columns>0).sum()),'low_support_cells':int(((b.n_columns>0)&~b.display_supported).sum()),'display_support_rule':'n_columns>=30 AND n_dates>=10; descriptive safeguard, not a significance test','estimator':'column height-bin mean from exact piecewise-linear flux integral; within-date mean then equal mean over dates available in cell','below_ground':'whole height-bin coverage required per column; no zero filling','n_profiles_with_any_height_bin':int(np.isfinite(values).any(axis=1).sum()),'limits_supported_Wm2':[float(b.loc[b.display_supported,'date_balanced_mean_Wm2'].min()),float(b.loc[b.display_supported,'date_balanced_mean_Wm2'].max())]}
(O/'aggregation_QA.json').write_text(json.dumps(qa,indent=2),encoding='utf-8');print(json.dumps(qa,indent=2),flush=True)
