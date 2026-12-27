"""Publish fresh input-only manifests and reductions; compare old arrays afterwards."""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent;BASE=(Path(__file__).resolve().parents[3]/'outputs/public_model_sensitivity_20260926')
def save(path,o):path.write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def counts(p,stage):return dict(stage=stage,columns=len(p),frames=int(p.frame_key.nunique()),dates=int(p.date.astype(str).nunique()),months=int(p.frame_key.str[:6].nunique()))
def main():
 out=HERE/'numerical_validation_v2';out.mkdir(exist_ok=True)
 p=pd.read_parquet(HERE/'annual/com_columns/profile_audit.parquet');p['date']=p.date.astype(str);p['month']=p.date.str[:6];eligible=p[p.input_column_eligible].copy().sort_values('profile_id');assert eligible.profile_id.is_unique
 # This is scientific input eligibility only, no old numerical acceptance.
 eligible.to_csv(out/'annual_manifest.csv',index=False,encoding='utf-8-sig')
 (HERE/'input_manifest_READY.json').write_text(json.dumps(dict(status='READY_FOR_FRESH_SOLVER',manifest=str(out/'annual_manifest.csv'),model_columns=str(HERE/'annual/com_columns/columns'),rain_columns=str(HERE/'rain_v2/columns'),columns=len(eligible),dates=int(eligible.date.nunique()),months=int(eligible.month.nunique()),old_convergence_read=False,old_flux_read=False),ensure_ascii=False,indent=2),encoding='utf-8')
 native=pd.concat([pd.read_parquet(x) for x in (HERE/'annual/native_screen/profiles').glob('*.parquet')],ignore_index=True);target=pd.read_parquet(HERE/'annual/target_screen/all_candidates.parquet');lineage=pd.read_parquet(HERE/'annual/target_screen/lineage_qualified_candidates.parquet')
 steps=[counts(native,'TP/cloud native TC daylight acquisition'),counts(target,'Strict EBD >300m above highest TC cloud; aerosol QA/match'),counts(lineage[lineage.input_lineage_compatible],'Exact CAP input TC/EBD identifiers'),counts(lineage[lineage.preliminary_input_eligible],'Exact lineage + CAP match + quality0 + positive target overlap'),counts(p,'Available exact COM CAP lineage audited')]
 current=p.copy()
 gatecols=['alignment_ok','full_gas_grid_ok','surface_albedo_ok','full_cloud_inputs_ok','cloud_quality_ok']
 for col in gatecols:
  if col in current:current=current[current[col].eq(True)];steps.append(counts(current,'COM successive '+col))
 if 'com_cap_quality' in current:current=current[current.com_cap_quality.isin([0,1])];steps.append(counts(current,'COM quality 0/1'))
 if 'com_aerosol_extinction_quality' in current:current=current[current.com_aerosol_extinction_quality.eq(0)];steps.append(counts(current,'COM aerosol quality0'))
 current=current[current.local_target_300m.eq(True)];steps.append(counts(current,'COM contiguous native retained target >=300m'));steps.append(counts(eligible,'Fresh scientific input eligible (before optical/numerical acceptance)'))
 pd.DataFrame(steps).to_csv(HERE/'cohort_reduction_ledger.csv',index=False,encoding='utf-8-sig')
 reasons=[]
 for col in ['alignment_ok','full_gas_grid_ok','surface_albedo_ok','full_cloud_inputs_ok','cloud_quality_ok','full_column_gate','local_target_300m']:
  if col in p:reasons.append(dict(reason=col,false=int(p[col].eq(False).sum()),missing=int(p[col].isna().sum()),interpretation='nonexclusive failure counts; successive filter counts in cohort ledger'))
 if 'com_cap_quality' in p:reasons.append(dict(reason='COM quality outside0/1',false=int((~p.com_cap_quality.isin([0,1])&p.com_cap_quality.notna()).sum()),missing=int(p.com_cap_quality.isna().sum())))
 if 'com_aerosol_extinction_quality' in p:reasons.append(dict(reason='COM aerosol quality not0',false=int((p.com_aerosol_extinction_quality.ne(0)&p.com_aerosol_extinction_quality.notna()).sum()),missing=int(p.com_aerosol_extinction_quality.isna().sum())))
 pd.DataFrame(reasons).to_csv(HERE/'input_gate_failures_nonexclusive.csv',index=False,encoding='utf-8-sig')
 hashes=[];comparison=[];oldroot=BASE/'annual/com_columns/columns';common=added=0
 for row in eligible.itertuples():
  path=Path(row.column_file);assert path.parent==HERE/'annual/com_columns/columns';hashes.append(dict(profile_id=row.profile_id,kind='fresh_COM_column',path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size))
  rain=HERE/'rain_v2/columns'/(row.profile_id+'.npz')
  if rain.exists():hashes.append(dict(profile_id=row.profile_id,kind='fresh_CAP_rain_radius',path=str(rain),sha256=hashlib.sha256(rain.read_bytes()).hexdigest(),bytes=rain.stat().st_size))
  old=oldroot/path.name
  if old.exists():
   common+=1
   with np.load(path) as new,np.load(old) as previous:
    shared=set(new.files)&set(previous.files);different=[];maxdiff=0.
    for key in shared:
     x,y=new[key],previous[key]
     same=np.array_equal(x,y,equal_nan=True) if x.dtype.kind in 'fc' and y.dtype.kind in 'fc' else np.array_equal(x,y)
     if not same:different.append(key)
     if x.shape==y.shape and x.dtype.kind in 'fc' and y.dtype.kind in 'fc':
      finite=np.isfinite(x)&np.isfinite(y)
      if finite.any():maxdiff=max(maxdiff,float(np.max(abs(x[finite]-y[finite]))))
    comparison.append(dict(profile_id=row.profile_id,old_array_comparison='MATCH' if not different else 'DIFFERENT',different_fields='|'.join(sorted(different)),max_numeric_difference=maxdiff))
  else:added+=1;comparison.append(dict(profile_id=row.profile_id,old_array_comparison='NEW_ID',different_fields='',max_numeric_difference=None))
 pd.DataFrame(hashes).to_csv(HERE/'fresh_npz_hashes.csv',index=False,encoding='utf-8-sig');pd.DataFrame(comparison).to_csv(HERE/'post_build_old_array_comparison.csv',index=False,encoding='utf-8-sig')
 # Explicitly AFTER new manifest publication, old IDs/arrays are comparison-only.
 old_ids={x.stem for x in oldroot.glob('*.npz')};new_ids=set(eligible.profile_id)
 save(HERE/'post_build_id_comparison.json',dict(comparison_only_no_selection=True,new_eligible=len(new_ids),old_npz_count=len(old_ids),intersection=len(old_ids&new_ids),fresh_only=sorted(new_ids-old_ids),old_only=sorted(old_ids-new_ids),array_comparisons={status:sum(r['old_array_comparison']==status for r in comparison) for status in ['MATCH','DIFFERENT','NEW_ID']}))
 inv=pd.read_csv(HERE/'annual/fresh_local_product_inventory.csv');src=pd.read_csv(HERE/'annual/annual_source_universe.csv');com=pd.read_csv(HERE/'annual/fresh_exact_lineage_com_manifest.csv')
 paths=set(src.tc_path.dropna())|set(src.cap_path.dropna())|set(src.ebd_local_path.dropna())|set(com.local_h5.dropna());files=inv[inv.path.isin(paths)].copy();files['native_h5_content_sha256_status']='pending_phase2';files.to_csv(HERE/'selected_native_source_files.csv',index=False,encoding='utf-8-sig')
 codes=[]
 for path in sorted(HERE.rglob('*.py')):codes.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
 pd.DataFrame(codes).to_csv(HERE/'fresh_source_code_hashes.csv',index=False,encoding='utf-8-sig')
 stages={}
 for name,path in [('registry',HERE/'annual/registry_summary.json'),('TC',HERE/'annual/native_screen/summary.json'),('EBD',HERE/'annual/target_screen/summary.json'),('CAP_lineage',HERE/'annual/target_screen/lineage_summary.json'),('SPA',HERE/'annual/solar_geometry/summary.json'),('COM',HERE/'annual/com_columns/summary.json'),('rain',HERE/'rain_v2/summary.json')]:stages[name]=json.loads(path.read_text(encoding='utf-8'))
 save(HERE/'fresh_source_summary.json',dict(status='FRESH_NATIVE_INPUT_CHAIN_COMPLETE',columns=len(eligible),frames=int(eligible.frame_key.nunique()),dates=int(eligible.date.nunique()),months=int(eligible.month.nunique()),raw_product_stages=stages,cohort_ledger=steps,input_npz_hashes=len(hashes),source_h5_files_registered=len(files),source_h5_full_hashes='phase2 separate, no block on new manifest',old_outputs_used_to_select=False,old_fluxes_or_convergence_read=False,old_array_comparison_started_after_manifest_published=True))
 print(json.dumps(dict(status='READY',manifest=str(out/'annual_manifest.csv'),columns=len(eligible),frames=int(eligible.frame_key.nunique()),dates=int(eligible.date.nunique()),old_ids_common=common,fresh_only=added),ensure_ascii=False),flush=True)
if __name__=='__main__':main()
