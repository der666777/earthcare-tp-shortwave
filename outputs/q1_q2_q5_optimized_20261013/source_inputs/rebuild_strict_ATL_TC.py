"""Fresh native ATL-AER/TC existence mapping on newly extracted COM profiles."""
from pathlib import Path
import ast,sys,json,hashlib,re
import h5py,numpy as np,pandas as pd
from concurrent.futures import ThreadPoolExecutor,as_completed
from build_fresh_registry import scan
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'strict_geometry';OUT.mkdir(exist_ok=True)
from geometry_helpers import read, nearest, distance, blocks, edges
def selected(g,ix,name):
 lo,hi=int(ix.min()),int(ix.max());return read(g[name],slice(lo,hi+1))[ix-lo]
def process(key,group,source,aer):
 dest=OUT/'frames'/(key+'.json');table=OUT/'profiles'/(key+'.csv')
 if dest.exists():return json.loads(dest.read_text(encoding='utf-8'))
 rows=[];group=group.sort_values('profile_id');t=group.time.to_numpy();lat=group.lat.to_numpy();lon=group.lon.to_numpy();suffix=group.profile_id.str.rsplit('_',n=1).str[1].astype(int).to_numpy()
 with h5py.File(source['tc_path']) as tf:
  tg=tf['ScienceData'];tt=read(tg['time'])+946684800;jtc=nearest(t,tt);tcdt=tt[jtc]-t;tckm=distance(lat,lon,selected(tg,jtc,'latitude'),selected(tg,jtc,'longitude'))
  th=selected(tg,jtc,'height');te=selected(tg,jtc,'elevation');tgeo=selected(tg,jtc,'geoid_offset');cp=selected(tg,jtc,'CPR_target_classification');cd=selected(tg,jtc,'CPR_detection_status');at=selected(tg,jtc,'ATLID_target_classification');q=selected(tg,jtc,'quality_status')
 if aer is None:
  for pid in group.profile_id:rows.append(dict(profile_id=pid,frame_key=key,status='missing_raw_ATL_AER',has_strict_above_target=None,cross_product_mapping_pass=False))
 else:
  with h5py.File(aer) as af:
   ag=af['ScienceData'];aid=af['HeaderData/FixedProductHeader/File_Name'][()].decode().strip();ta=read(ag['time'])+946684800;ja=nearest(t,ta);adt=ta[ja]-t;akm=distance(lat,lon,selected(ag,ja,'latitude'),selected(ag,ja,'longitude'))
   ah=selected(ag,ja,'height');ae=selected(ag,ja,'elevation');ageo=selected(ag,ja,'geoid_offset');ext=selected(ag,ja,'particle_extinction_coefficient_355nm');aq=selected(ag,ja,'quality_status');eq=selected(ag,ja,'extended_data_quality_status');simple=selected(ag,ja,'simple_classification');ray=selected(ag,ja,'rayleigh_detection_status');typ=selected(ag,ja,'aerosol_classification')
   assert ag['particle_extinction_coefficient_355nm'].attrs['units'].decode()=='m-1' if isinstance(ag['particle_extinction_coefficient_355nm'].attrs['units'],bytes) else ag['particle_extinction_coefficient_355nm'].attrs['units']=='m-1'
  # Independent raw rechecks; these are stronger than path/index-only joins.
  matches=[]
  for product,path,expected_ix in [('EBD',source['ebd_local_path'],group.ebd_index.to_numpy()),('CAP',source['cap_path'],None)]:
   with h5py.File(path) as f:
    g=f['ScienceData'];clock=read(g['time'])+946684800;ix=nearest(t,clock);dt=clock[ix]-t;km=distance(lat,lon,selected(g,ix,'latitude'),selected(g,ix,'longitude'))
    good=(abs(dt)<=.5)&(km<=1.)
    if expected_ix is not None:good &= ix==expected_ix
    matches.append(good)
  cross=(abs(tcdt)<=.5)&(tckm<=1.)&(jtc==suffix)&(abs(adt)<=.5)&(akm<=1.)&(ja==suffix)&matches[0]&matches[1]&group.alignment_ok.eq(True).to_numpy()&group.com_cap_lineage_match.eq(True).to_numpy()
  for k,pid in enumerate(group.profile_id):
   alow,ahigh=edges(ah[k],ae[k]);adz=ahigh-alow;valid=np.isfinite(ah[k])&(ah[k]>ae[k])&np.isfinite(ext[k])&(ext[k]>=0)&(aq[k]==0)&(eq[k]==0)&(simple[k]==3)&(ray[k]==1)&np.isin(typ[k],[1,2,3,4,5,6])&(adz>0)&(adz<2000)
   aerosol=[(float(alow[ix].min()-ageo[k]),float(ahigh[ix].max()-ageo[k])) for ix in blocks(valid) if len(ix)>=5 and (ahigh[ix].max()-alow[ix].min())>=150.]
   low,high=edges(th[k],te[k]);dz=high-low;radar=np.isin(cp[k],[2,3,9])&np.isin(cd[k],[5,6,8,9]);lidar=np.isin(at[k],[1,2,3])&np.isin(q[k],[2,3]);validcloud=(radar|lidar)&np.isfinite(th[k])&(th[k]>te[k])&(dz>0)&(dz<2000)
   cloud=[(float(low[ix].min()-tgeo[k]),float(high[ix].max()-tgeo[k])) for ix in blocks(validcloud) if len(ix)>=2]
   status='joint_detection' if aerosol and cloud else 'no_QC_aerosol_layer' if not aerosol else 'no_reliable_cloud_layer';strict=any(bottom>max(c[1] for c in cloud) for bottom,_ in aerosol) if aerosol and cloud else None
   rows.append(dict(profile_id=pid,frame_key=key,date=key[:8],geometry_status=status,has_strict_above_target=strict,cross_product_mapping_pass=bool(cross[k]),n_aerosol_layers=len(aerosol),n_cloud_layers=len(cloud),ATL_source_file=str(aer),ATL_file_id=aid,ATL_native_index=int(ja[k]),TC_native_index=int(jtc[k]),ATL_time_offset_s=float(adt[k]),ATL_distance_km=float(akm[k]),TC_time_offset_s=float(tcdt[k]),TC_distance_km=float(tckm[k]),TC_geoid_offset_m=float(tgeo[k]),ATL_geoid_offset_m=float(ageo[k]),max_aerosol_base_gap_m=float(max(b for b,_ in aerosol)-max(c[1] for c in cloud)) if aerosol and cloud else None))
   accepted_bins=np.zeros(len(valid),bool)
   for ix in blocks(valid):
    if len(ix)>=5 and (ahigh[ix].max()-alow[ix].min())>=150. and cloud and float(alow[ix].min()-ageo[k])>max(c[1] for c in cloud):accepted_bins[ix]=True
   tau=float(np.sum(ext[k][accepted_bins]*adz[accepted_bins]))
   dusttau=float(np.sum(ext[k][accepted_bins&np.isin(typ[k],[1,5,6])]*adz[accepted_bins&np.isin(typ[k],[1,5,6])]))
   rows[-1].update(ATL_above_cloud_tau355=tau if cross[k] and strict else None,ATL_dust_tau_fraction=dusttau/tau if cross[k] and strict and tau>0 else None)
 pd.DataFrame(rows).to_csv(table,index=False,encoding='utf-8-sig');state=dict(frame_key=key,profiles=len(rows),strict=sum(r.get('has_strict_above_target') is True and r['cross_product_mapping_pass'] for r in rows));dest.write_text(json.dumps(state),encoding='utf-8');return state
def main():
 for name in ['frames','profiles']:(OUT/name).mkdir(exist_ok=True)
 candidates={};inventory=[]
 for root in [Path(__file__).resolve().parents[3]/'native',(Path(__file__).resolve().parents[3]/'data')]:
  for path in scan(root):
   if '_ATL_AER_2A_' not in path.name:continue
   date=re.findall(r'_(20\d{6})T',path.name)
   if not date or not '20241201'<=date[0]<'20251201':continue
   key=date[0]+'_'+path.stem.split('_')[-1];inventory.append(dict(frame_key=key,path=str(path),product_id=path.stem,bytes=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns))
   if key not in candidates or path.name>Path(candidates[key]).name:candidates[key]=str(path)
 pd.DataFrame(inventory).to_csv(OUT/'fresh_ATL_AER_inventory.csv',index=False,encoding='utf-8-sig')
 p=pd.read_csv(HERE/'numerical_validation_v2/annual_manifest.csv',dtype={'date':str,'month':str});target=pd.read_parquet(HERE/'annual/target_screen/lineage_qualified_candidates.parquet');p=p.merge(target[['profile_id','time','lat','lon','ebd_index']],on='profile_id',validate='one_to_one');source=pd.read_csv(HERE/'annual/annual_source_universe.csv').set_index('frame_key');done=[]
 with ThreadPoolExecutor(max_workers=2) as pool:
  tasks={pool.submit(process,key,g,source.loc[key].to_dict(),candidates.get(key)):key for key,g in p.groupby('frame_key')}
  for f in as_completed(tasks):
   done.append(f.result())
   if len(done)%50==0:print('Fresh independent ATL/TC mapping',len(done),'/',len(tasks),flush=True)
 table=pd.concat([pd.read_csv(path,dtype={'date':str}) for path in (OUT/'profiles').glob('*.csv')],ignore_index=True);assert set(table.profile_id)==set(p.profile_id);table.to_csv(OUT/'fresh_core_mapping.csv',index=False,encoding='utf-8-sig')
 summary=dict(status='FRESH_RAW_ATL_TC_MAPPING_COMPLETE',profiles=len(table),frames=int(table.frame_key.nunique()),joint_detection=int(table.geometry_status.eq('joint_detection').sum()),raw_spacetime_and_index_mapping_pass=int(table.cross_product_mapping_pass.eq(True).sum()),strict_and_mapping=int((table.has_strict_above_target.eq(True)&table.cross_product_mapping_pass.eq(True)).sum()),old_derived_mapping_used=False,raw_AER_version_policy='latest lexicographic native file per frame as historical layer ETL; report exact source id/path',AER_main_layer_rule='QC0/extended0/simple3/rayleigh1/type1..6/finite ext>=0/above surface; >=5bins and>=150m',TC_rule='CPR2/3/9 with detection5/6/8/9 union ATLID1/2/3 with quality2/3; >=2 consecutive bins; geoid-corrected MSL',strict='at least one AER base > highest reliable TC cloud top',source_method_sha256=hashlib.sha256(origin.read_bytes()).hexdigest())
 save=OUT/'summary.json';save.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
