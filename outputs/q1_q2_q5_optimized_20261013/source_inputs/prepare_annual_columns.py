"""Outcome-blind annual COM input preparation with exact CAP lineage and local target audit.

These are input columns, not solver-ready profiles or a frozen final cohort.
Validated SPA geometry is attached after the audit, including resumed columns.
"""
from concurrent.futures import ThreadPoolExecutor,as_completed
import json,sys,time
from pathlib import Path
from types import SimpleNamespace
import h5py
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=Path(__file__).resolve().parents[3]

from model.extract_com_column import extract
from audit_partial_target_expansion import audit_profile,retained_segment
from native_array_cache import NativeArrayCache,NativeDatasetCache

OUT=HERE/'annual/com_columns'

def process(key,group,source,item):
    started=time.monotonic()
    statepath=OUT/'frames'/(key+'.json')
    if statepath.exists():return json.loads(statepath.read_text())
    path=Path(item['local_h5'])
    if not path.is_file() or path.stat().st_size!=int(item['h5_bytes']):return dict(frame_key=key,status='pending_download')
    records=[]
    with h5py.File(path) as cf,h5py.File(source['ebd_local_path']) as ef:
        cg=NativeArrayCache(cf['ScienceData'])
        eg=NativeDatasetCache(ef['ScienceData'])
        inputs=cf['HeaderData/VariableProductHeader/SpecificProductHeader/InputFileList'][()].decode().splitlines()
        with h5py.File(source['cap_path']) as cap:capid=cap['HeaderData/FixedProductHeader/File_Name'][()].decode().strip()
        if capid not in inputs:return dict(frame_key=key,status='com_cap_lineage_mismatch',com_id=item['item_id'],required_cap=capid)
        for p in group.to_dict('records'):
            p.update(aer_index=p['ebd_index'],top=p['cloud_top_m'])
            try:
                a=audit_profile(SimpleNamespace(**p),eg,cg)
                # Select within each original EBD segment, avoiding accidental
                # bridging of disconnected segments in a single coarse COM bin.
                if a.get('alignment_ok'):
                    g=cg;j=int(np.argmin(abs(g['time'][:]+946684800-p['time'])));n=int(g['number_layers_above_surface'][j])
                    z=np.asarray(g['height_level'][:n+1,j]);lo=np.minimum(z[:-1],z[1:]);hi=np.maximum(z[:-1],z[1:])
                    ext=np.asarray(g['aerosol_extinction'][1,:n,j]);cls=np.asarray(g['aerosol_classification'][1,:n,j])
                    options=[]
                    for bottom,top,_ in json.loads(p['ebd_segments_json']):
                        low=np.maximum(lo,bottom);high=np.minimum(hi,top);width=np.maximum(0,high-low)
                        valid=(width>0)&np.isfinite(ext)&(ext>0)&(ext<1e30)&np.isin(cls,[1,2,3,4,5,6,10,11,12,13,14,15])
                        options.append(retained_segment(valid,width,low,high,ext))
                    best=max(options,key=lambda r:(r['retained_length_m'],r['retained_top_m']))
                    a.update(best,longest_valid_target_run_m=best['retained_length_m'],local_target_300m=best['retained_length_m']>=300)
                a.update(reserved_date=p['reserved_date'],com_id=item['item_id'],com_cap_lineage_match=True,solver_ready=False)
                a['input_column_eligible']=bool(a.get('alignment_ok') and a.get('full_column_gate') and a.get('local_target_300m'))
                if a['input_column_eligible']:
                    inp=SimpleNamespace(profile_unix_s=p['time'],latitude=p['lat'],longitude=p['lon'],solar_zenith_deg=np.nan)
                    arr,j,i,n=extract(cg,inp)
                    low=np.minimum(arr['height_level_m'][:-1],arr['height_level_m'][1:]);high=np.maximum(arr['height_level_m'][:-1],arr['height_level_m'][1:])
                    overlap=np.maximum(0,np.minimum(high,a['retained_top_m'])-np.maximum(low,a['retained_bottom_m']))
                    mask=np.zeros(n,dtype=bool);mask[a['retained_start_layer']:a['retained_stop_layer']+1]=True
                    overlap[~mask]=0
                    arr.update(target_overlap_m=overlap,target_fraction=overlap/(high-low),solar_zenith_screen_deg=np.array(p['solar_zenith_screen_deg']),profile_time_unix_s=np.array(p['time']),latitude_deg=np.array(p['lat']),longitude_deg=np.array(p['lon']),cloud_top_m=np.array(p['cloud_top_m']))
                    np.savez_compressed(OUT/'columns'/(p['profile_id']+'.npz'),**arr)
                    a['column_file']=str(OUT/'columns'/(p['profile_id']+'.npz'))
                records.append(a)
            except (ValueError,KeyError,IndexError) as e:
                records.append(dict(profile_id=p['profile_id'],frame_key=key,date=p['date'],input_column_eligible=False,error=str(e),solver_ready=False))
    q=pd.DataFrame(records);q.to_parquet(OUT/'profiles'/(key+'.parquet'),index=False)
    state=dict(frame_key=key,status='complete',audited_profiles=len(q),prepared_columns=int(q.input_column_eligible.sum()),solver_ready=False,native_COM_cache_bytes=cg.bytes,native_EBD_cache_bytes=eg.bytes,seconds=time.monotonic()-started,io_adapter='verified per-frame native array cache; EBD attrs/isolated slices preserved')
    statepath.write_text(json.dumps(state),encoding='utf-8');return state

def main():
    for d in ['frames','profiles','columns']:(OUT/d).mkdir(parents=True,exist_ok=True)
    p=pd.read_parquet(HERE/'annual/target_screen/lineage_qualified_candidates.parquet');p=p[p.preliminary_input_eligible]
    src=pd.read_csv(HERE/'annual/annual_source_universe.csv').set_index('frame_key')
    m=pd.read_csv(HERE/'annual/fresh_exact_lineage_com_manifest.csv').set_index('key')
    states=[]
    with ThreadPoolExecutor(max_workers=2) as ex:
        fs={ex.submit(process,k,g,src.loc[k].to_dict(),m.loc[k].to_dict()):k for k,g in p.groupby('frame_key') if k in m.index}
        for i,f in enumerate(as_completed(fs),1):
            try:states.append(f.result())
            except Exception as e:states.append(dict(frame_key=fs[f],status='failed',error=type(e).__name__+': '+str(e)))
            if i%50==0:print(f'COM input audit {i}/{len(fs)}',flush=True)
    pd.DataFrame(states).to_csv(OUT/'frame_status.csv',index=False)
    files=list((OUT/'profiles').glob('*.parquet'))
    q=pd.concat([pd.read_parquet(x) for x in files],ignore_index=True) if files else pd.DataFrame()
    if len(q):
        solar=pd.read_parquet(HERE/'annual/solar_geometry/annual_solar_geometry.parquet').set_index('profile_id')
        solar_status=json.loads((HERE/'annual/solar_geometry/summary.json').read_text())
        assert solar_status['public_model_solar_geometry_validated']
        for row in q.loc[q.input_column_eligible].to_dict('records'):
            path=Path(row['column_file'])
            with np.load(path) as f:arr={k:f[k] for k in f.files}
            angle=float(solar.loc[row['profile_id'],'spa_sza_deg'])
            if not np.isfinite(arr['solar_zenith_deg']) or float(arr['solar_zenith_deg'])!=angle:
                arr['solar_zenith_deg']=np.array(angle)
                arr['solar_geometry_source']=np.array('pvlib_0.15.2_NREL_SPA_unrefracted')
                temp=path.with_suffix('.tmp.npz');np.savez_compressed(temp,**arr);temp.replace(path)
        q['solar_geometry_validated']=True
        q.to_parquet(OUT/'profile_audit.parquet',index=False);q['month']=q.frame_key.str[:6]
        q.groupby('month').agg(audited_profiles=('profile_id','size'),prepared_columns=('input_column_eligible','sum')).to_csv(OUT/'monthly_counts.csv')
    summary=dict(candidate_profiles=len(p),audited_profiles=len(q),prepared_columns=int(q.input_column_eligible.sum()) if len(q) else 0,frame_status_counts=pd.DataFrame(states).status.value_counts().to_dict(),solver_ready=False,solar_geometry_validation_pending=not bool(len(q)),final_cohort=False,sealed_fluxes_read=False)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
