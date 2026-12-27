"""Read-only, exact-input-lineage matching to official 1D ACM-RT fluxes."""
from pathlib import Path
import sys,json,re,time
R=Path(__file__).parent;W=R.parent;S=R/'source';S.mkdir(exist_ok=True)
import numpy as np,pandas as pd,h5py
a=pd.read_csv(W/'amt_expanded_integrated_20261102/source/analysis_master.csv')
inv=pd.read_csv(W/'q1_q2_q5_optimized_20261013/q5_source/inventory/native_products_unique.csv')
rt=inv[inv['product'].eq('ACM_RT__2B')].copy();out=[];frames=[];versions=[];start=time.monotonic()
def dec(x):return x.decode() if isinstance(x,bytes) else str(x)
def read(f,key,index=None):
 d=f['ScienceData/'+key];x=np.asarray(d[...] if index is None else d[index],float)
 return np.where(abs(x)>1e30,np.nan,x)
for number,(frame,g) in enumerate(a.groupby('frame_key',sort=True),1):
 candidates=rt[(rt.frame_key==frame)&rt.baseline.eq(g.com_baseline.iloc[0])]
 matched=[]
 for r in candidates.itertuples():
  with h5py.File(r.path,'r') as f:
   inputs=dec(f['HeaderData/VariableProductHeader/SpecificProductHeader/InputFileList'][()]);branch=read(f,'atmosphere_classification_1D_RT')
   if not any(cid in inputs.splitlines() for cid in g.com_id.unique()):continue
   matched.append((r.path,inputs,branch))
 if not matched:
  frames.append(dict(frame_key=frame,status='no_exact_COM_lineage',n=len(g)));continue
 # A branch value2 identifies the same ACM-CAP atmospheric state used locally.
 path,inputs,branch=sorted(matched,key=lambda x:x[0])[-1]
 with h5py.File(path,'r') as f:
  if not np.any(branch==2):frames.append(dict(frame_key=frame,status='no_CAP_branch',n=len(g)));continue
  br=int(np.flatnonzero(branch==2)[0]);t=read(f,'time')+946684800.;lat=read(f,'latitude_active');lon=read(f,'longitude_active');sza=read(f,'solar_zenith_angle');quality=read(f,'quality_status',(br,slice(None)))
  nominalsolar=float(f['HeaderData/VariableProductHeader/SpecificProductHeader/total_solar_irradiance'][()])
  for row in g.itertuples():
   p=np.load(W/'q1_q2_q5_optimized_20261013/source_inputs/annual/com_columns/columns'/f'{row.profile_id}.npz')
   tm=float(p['profile_time_unix_s']);j=int(np.nanargmin(abs(t-tm)));dt=abs(t[j]-tm)
   la0=np.deg2rad(float(p['latitude_deg']));la=np.deg2rad(lat[j]);dl=np.deg2rad(lon[j]-float(p['longitude_deg']));dist=6371*2*np.arcsin(np.sqrt(np.sin((la-la0)/2)**2+np.cos(la)*np.cos(la0)*np.sin(dl/2)**2))
   z=read(f,'height_levels',(j,slice(None)));down=read(f,'flux_down_solar_1d_all_sky',(br,j,slice(None)));up=read(f,'flux_up_solar_1d_all_sky',(br,j,slice(None)));valid=np.isfinite(down)&np.isfinite(up)&np.isfinite(z);idx=np.flatnonzero(valid)
   if len(idx)<2:out.append(dict(profile_id=row.profile_id,matched=False,reason='missing_flux'));continue
   first,last=idx[0],idx[-1];localz=p['height_level_m'];height_error=max(abs(z[first]-localz[0]),abs(z[last]-localz[-1]));accept=dt<=.2 and dist<=1.5 and height_error<=1.
   archive=W/'q2_literature_v2_run_20261014/M1/profiles'/f'{row.profile_id}.json';rec=json.loads(archive.read_text())
   if rec['status']!='complete':rec=json.loads((W/'q2_literature_v2_run_20261014/repairs/M1/profiles'/f'{row.profile_id}.json').read_text())
   metrics=rec['precision_results']['L1_s1_c1'];localdown=float(p['irradiance_solar_wm2'])*np.cos(np.deg2rad(float(p['solar_zenith_deg'])))
   out.append(dict(profile_id=row.profile_id,date=row.date,matched=bool(accept),reason='matched' if accept else 'matching_gate_failed',official_path=path,rt_index=j,rt_quality=quality[j],time_error_s=dt,distance_km=dist,height_error_m=height_error,official_sza=sza[j],local_sza=float(p['solar_zenith_deg']),official_irradiance=nominalsolar,local_irradiance=float(p['irradiance_solar_wm2']),official_toa_down=down[first],official_toa_up=up[first],official_toa_net=down[first]-up[first],official_sfc_down=down[last],official_sfc_up=up[last],official_sfc_net=down[last]-up[last],local_toa_net=metrics['toa_on'],local_sfc_net=metrics['sfc_on'],local_toa_down=localdown,local_toa_up=localdown-metrics['toa_on'],fine_factor=rec['precision_factor']))
  vh='HeaderData/VariableProductHeader/MainProductHeader/'
  versions.append(dict(product='ACM-RT',baseline=g.com_baseline.iloc[0],path=path,file_version=dec(f['HeaderData/FixedProductHeader/File_Version'][()]),creator_version=dec(f['HeaderData/FixedProductHeader/Source/Creator_Version'][()]),processor_major=int(f[vh+'processorMajorVersion'][()]),processor_minor=int(f[vh+'processorMinorVersion'][()]),input_files=inputs))
  frames.append(dict(frame_key=frame,status='extracted',n=len(g),official_path=path))
 if number%25==0:print(number,'/',a.frame_key.nunique(),'rows',len(out),flush=True)
pd.DataFrame(out).to_csv(S/'official_flux_matched.csv',index=False,encoding='utf-8-sig');pd.DataFrame(frames).to_csv(S/'official_matching_frames.csv',index=False)
pd.DataFrame(versions).to_csv(S/'official_product_versions.csv',index=False,encoding='utf-8-sig')
summary=dict(n_source=len(a),source_frames=a.frame_key.nunique(),extracted=len(out),matched=sum(x.get('matched',False) for x in out),frame_status=pd.Series([x['status'] for x in frames]).value_counts().to_dict(),seconds=time.monotonic()-start)
(R/'official_extraction_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(summary)
