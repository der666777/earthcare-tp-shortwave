"""Fresh local native-file inventory and exact-lineage path registration, no outcomes."""
from pathlib import Path
import os,re,json,hashlib,time
import h5py,pandas as pd
HERE=Path(__file__).resolve().parent;ROOT=Path(__file__).resolve().parents[3];BASE=ROOT/'outputs/public_model_sensitivity_20260926';OUT=HERE/'annual';OUT.mkdir(parents=True,exist_ok=True)
PRODUCTS={'TC':'_AC__TC__2B_','CAP':'_ACM_CAP_2B_','EBD':'_ATL_EBD_2A_','COM':'_ACM_COM_2B_'}
def decode(v):return v.decode().strip() if isinstance(v,bytes) else str(v).strip()
def header(path):
 with h5py.File(path) as f:
  identity=decode(f['HeaderData/FixedProductHeader/File_Name'][()]);inputs=decode(f['HeaderData/VariableProductHeader/SpecificProductHeader/InputFileList'][()]).splitlines()
 return identity,[x.strip() for x in inputs if x.strip()]
def scan(root):
 stack=[root]
 while stack:
  current=stack.pop()
  try:
   with os.scandir(current) as entries:
    for e in entries:
     if e.is_dir(follow_symlinks=False):stack.append(e.path)
     elif e.is_file(follow_symlinks=False) and e.name.lower().endswith('.h5'):yield Path(e.path)
  except (PermissionError,FileNotFoundError):continue
def main():
 start=time.monotonic();records=[]
 for root in [Path(__file__).resolve().parents[3]/'native',ROOT/'data']:
  for path in scan(root):
   product=next((p for p,token in PRODUCTS.items() if token in path.name),None)
   if product is None:continue
   dates=re.findall(r'_(20\d{6})T',path.name)
   if not dates or not '20241201'<=dates[0]<'20251201':continue
   key=dates[0]+'_'+path.stem.split('_')[-1];records.append(dict(product=product,frame_key=key,date=dates[0],month=dates[0][:6],product_id=path.stem,path=str(path),bytes=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns))
 inv=pd.DataFrame(records).sort_values(['product','frame_key','product_id','path']);inv.to_csv(OUT/'fresh_local_product_inventory.csv',index=False,encoding='utf-8-sig')
 old_path=BASE/'annual/annual_source_universe.csv';old=pd.read_csv(old_path,dtype={'date':str,'month':str}).fillna('').set_index('frame_key')
 choices={};id_paths={}
 for r in inv.to_dict('records'):choices.setdefault((r['product'],r['frame_key']),[]).append(r);id_paths.setdefault(r['product_id'],r['path'])
 # Manifests are path/version registries only, never candidate or convergence filters.
 manifests=[ROOT/'outputs/above_cloud_rerun_20260923/solver_pilot_20260924/acm_com_bulk/manifest.csv',BASE/'annual/downloads/com/manifest.csv',BASE/'annual/downloads/com_supplement/manifest.csv']
 registered_com=pd.concat([pd.read_csv(x) for x in manifests if x.exists()],ignore_index=True).drop_duplicates('key',keep='last').set_index('key')
 sources=[];selection=[];comrows=[];header_rows=[];headcache={}
 def gethead(path):
  if path not in headcache:
   identity,inputs=header(path);headcache[path]=(identity,inputs);header_rows.append(dict(path=path,product_id=identity,input_ids=inputs))
  return headcache[path]
 tcframes=sorted({k for p,k in choices if p=='TC'})
 for key in tcframes:
  previous=old.loc[key].to_dict() if key in old.index else {};tcs=choices['TC',key];preferred=previous.get('tc_path','');tc=next((r for r in tcs if r['path']==preferred),max(tcs,key=lambda r:r['product_id']))
  tcid,_=gethead(tc['path']);caps=choices.get(('CAP',key),[]);cap=next((r for r in caps if r['path']==previous.get('cap_path','')),None)
  if cap is None:
   exactcaps=[r for r in caps if tcid in gethead(r['path'])[1]];cap=max(exactcaps or caps,key=lambda r:r['product_id']) if caps else None
  capid,inputs=gethead(cap['path']) if cap else ('',[])
  ebd_required=next((x for x in inputs if '_ATL_EBD_2A_' in x),'');ebds=choices.get(('EBD',key),[])
  ebd=next((r for r in ebds if r['product_id']==ebd_required),None)
  if ebd is None:ebd=next((r for r in ebds if r['path']==previous.get('ebd_local_path','')),max(ebds,key=lambda r:r['product_id']) if ebds else None)
  row=dict(frame_key=key,date=key[:8],month=key[:6],tc_baseline=tcid.split('_')[1][-2:],reserved_date=bool(previous.get('reserved_date',False)),old_registry_frame=key in old.index,tc_path=tc['path'],tc_local=True,cap_path=cap['path'] if cap else '',cap_local=bool(cap),xmet_path=previous.get('xmet_path',''),xmet_local=bool(previous.get('xmet_local',False)),ebd_item_id=ebd['product_id'] if ebd else '',ebd_local_path=ebd['path'] if ebd else '',ebd_local=bool(ebd),ebd_bytes=ebd['bytes'] if ebd else 0,ebd_same_tc_baseline=bool(ebd and ebd['product_id'].split('_')[1][-2:]==tcid.split('_')[1][-2:]),source_registry_only=True)
  sources.append(row);selection.append(dict(frame_key=key,old_registry_frame=key in old.index,tc_changed=tc['path']!=preferred if preferred else None,cap_changed=row['cap_path']!=previous.get('cap_path','') if key in old.index else None,ebd_changed=row['ebd_local_path']!=previous.get('ebd_local_path','') if key in old.index else None,tc_versions=len(set(r['product_id'] for r in tcs)),cap_versions=len(set(r['product_id'] for r in caps)),ebd_versions=len(set(r['product_id'] for r in ebds))))
  coms=choices.get(('COM',key),[]);exactcom=[r for r in coms if capid and capid in gethead(r['path'])[1]]
  prefid=registered_com.loc[key,'item_id'] if key in registered_com.index else ''
  com=next((r for r in exactcom if r['product_id']==prefid),max(exactcom,key=lambda r:r['product_id']) if exactcom else None)
  if com:comrows.append(dict(key=key,item_id=com['product_id'],local_h5=com['path'],h5_bytes=com['bytes'],exact_cap_id=capid,registered_version=bool(com['product_id']==prefid),available_com_versions=len(set(r['product_id'] for r in coms))))
 pd.DataFrame(sources).to_csv(OUT/'annual_source_universe.csv',index=False,encoding='utf-8-sig');pd.DataFrame(selection).to_csv(OUT/'registry_changes_and_versions.csv',index=False,encoding='utf-8-sig');pd.DataFrame(comrows).to_csv(OUT/'fresh_exact_lineage_com_manifest.csv',index=False,encoding='utf-8-sig')
 (OUT/'native_header_lineage_registry.json').write_text(json.dumps(header_rows,ensure_ascii=False,indent=2),encoding='utf-8')
 summary=dict(status='FRESH_LOCAL_REGISTRY_COMPLETE',scope='2024-12-01 through2025-11-30 UTC',scan_roots=[str(Path(__file__).resolve().parents[3]/'native'),str(ROOT/'data')],local_copies=len(inv),unique_product_ids=int(inv.product_id.nunique()),by_product=inv.groupby('product').agg(copies=('path','size'),ids=('product_id','nunique'),frames=('frame_key','nunique'),dates=('date','nunique')).reset_index().to_dict('records'),tc_frames=len(tcframes),tc_dates=len(set(k[:8] for k in tcframes)),old_registered_frames=len(old),new_tc_frames=len(set(tcframes)-set(old.index)),missing_old_tc_frames=sorted(set(old.index)-set(tcframes)),exact_cap_com_frames=len(comrows),version_policy='Prefer original registered raw versions where available; fill local omissions with explicitly logged native exact input lineage; no old modeled profiles, fluxes or convergence read',old_registry_sha256=hashlib.sha256(old_path.read_bytes()).hexdigest(),elapsed_seconds=time.monotonic()-start)
 (OUT/'registry_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(summary,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
