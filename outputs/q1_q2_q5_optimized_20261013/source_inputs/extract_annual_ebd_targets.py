"""Resume native-track upper-cloud EBD/CAP input screening; no RT flux reads."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from screen_annual_native_tracks import read

HERE=Path(__file__).resolve().parent
OUT=HERE/'annual/target_screen'


def nearest(t,axis):
    assert np.all(np.diff(axis)>0)
    j=np.clip(np.searchsorted(axis,t),1,len(axis)-1)
    return np.where(abs(axis[j-1]-t)<=abs(axis[j]-t),j-1,j)


def edges(h):
    e=np.concatenate([h[:,:1]+(h[:,:1]-h[:,1:2])/2,(h[:,:-1]+h[:,1:])/2,h[:,-1:]+(h[:,-1:]-h[:,-2:-1])/2],axis=1)
    return np.minimum(e[:,:-1],e[:,1:]),np.maximum(e[:,:-1],e[:,1:])


def distance(a,b,c,d):
    a,b,c,d=map(np.deg2rad,[a,b,c,d])
    return 12742*np.arcsin(np.sqrt(np.clip(np.sin((a-c)/2)**2+np.cos(a)*np.cos(c)*np.sin((b-d)/2)**2,0,1)))


def selected(g,index,name):
    sl=slice(int(index.min()),int(index.max())+1)
    return read(g[name],sl)[index-index.min()]


def process(r):
    key=r['frame_key'];statefile=OUT/'frames'/(key+'.json')
    if statefile.exists():
        prior=json.loads(statefile.read_text())
        if prior.get('status')=='complete':return prior
    stats=dict(frame_key=key,month=key[:6],cloudy_profiles=int(r['cloudy_profiles']),status='pending')
    if not Path(r['ebd_local_path']).is_file():return dict(stats,status='missing_ebd')
    p=pd.read_parquet(HERE/'annual/native_screen/profiles'/(key+'.parquet'))
    with h5py.File(r['ebd_local_path']) as f:
        g=f['ScienceData'];t=read(g['time'])+946684800;j=nearest(p.time.to_numpy(),t)
        km=distance(p.lat.to_numpy(),p.lon.to_numpy(),selected(g,j,'latitude'),selected(g,j,'longitude'))
        match=(abs(t[j]-p.time.to_numpy())<=.5)&(km<=1)
        names=['height','simple_classification','rayleigh_detection_status','mie_detection_status','quality_status','extended_data_quality_status','particle_extinction_coefficient_355nm','particle_extinction_coefficient_355nm_error']
        a={n:selected(g,j,n) for n in names}
    lo,hi=edges(a['height']);ext=a['particle_extinction_coefficient_355nm'];err=a['particle_extinction_coefficient_355nm_error']
    good=(a['simple_classification']==3)&(a['rayleigh_detection_status']==1)&np.isin(a['mie_detection_status'],[0,1])&(a['quality_status']==0)&(a['extended_data_quality_status']==0)&np.isfinite(ext)&(ext>=0)&np.isfinite(err)&(err>=0)&np.isfinite(lo+hi)&(hi>lo)
    records=[]
    for i,row in enumerate(p.to_dict('records')):
        if not match[i]:continue
        loc=np.flatnonzero(good[i]);segments=[]
        for group in np.split(loc,np.flatnonzero(np.diff(loc)>1)+1):
            if len(group)<2:continue
            bottom=float(lo[i,group].min());top=float(hi[i,group].max())
            if bottom<row['cloud_top_m']+300 or bottom>=row['cloud_top_m']+3000:continue
            segments.append([bottom,top,float(np.sum(ext[i,group]*(hi[i,group]-lo[i,group])))])
        if not segments:continue
        row.update(ebd_index=int(j[i]),ebd_distance_km=float(km[i]),ebd_segment_count=len(segments),
            ebd_segments_json=json.dumps(segments),ebd_same_tc_baseline=bool(r['ebd_same_tc_baseline']),
            ebd_tau355_sum=sum(s[2] for s in segments),cap_match=False,cap_quality0=False,cap_positive_overlap=False,
            cap_tc_same_baseline=False,cap_missing=not bool(r['cap_local']))
        records.append(row)
    targets=pd.DataFrame(records)
    if len(targets) and r['cap_local']:
        with h5py.File(r['cap_path']) as f:
            g=f['ScienceData'];t=read(g['time'])+946684800;j=nearest(targets.time.to_numpy(),t)
            km=distance(targets.lat.to_numpy(),targets.lon.to_numpy(),selected(g,j,'latitude'),selected(g,j,'longitude'))
            targets['cap_match']=(abs(t[j]-targets.time.to_numpy())<=.2)&(km<=1.5)
            targets['cap_quality0']=selected(g,j,'quality_status')==0
            low,high=edges(selected(g,j,'height'));ae=selected(g,j,'aerosol_extinction')
            targets['cap_positive_overlap']=[any(np.any(np.isfinite(ae[i])&(ae[i]>0)&(high[i]>s[0])&(low[i]<s[1])) for s in json.loads(v)) for i,v in enumerate(targets.ebd_segments_json)]
            targets['cap_tc_same_baseline']=Path(r['cap_path']).name.split('_')[1][-2:]==r['tc_baseline']
    if len(targets):
        targets['preliminary_input_eligible']=targets.ebd_same_tc_baseline&targets.cap_tc_same_baseline&targets.cap_match&targets.cap_quality0&targets.cap_positive_overlap
        targets.to_parquet(OUT/'profiles'/(key+'.parquet'),index=False)
    stats.update(status='complete',ebd_matched_profiles=int(match.sum()),ebd_target_profiles=len(targets),
        preliminary_eligible_profiles=int(targets.preliminary_input_eligible.sum()) if len(targets) else 0,
        complete_com_column_screen_done=False)
    statefile.write_text(json.dumps(stats),encoding='utf-8');return stats


def main():
    for d in ['frames','profiles']:(OUT/d).mkdir(parents=True,exist_ok=True)
    frames=pd.read_csv(HERE/'annual/native_screen/cloudy_frame_inputs.csv').fillna('')
    stats=[]
    with ThreadPoolExecutor(max_workers=3) as ex:
        fs={ex.submit(process,r):r['frame_key'] for r in frames.to_dict('records')}
        for f in as_completed(fs):
            try:stats.append(f.result())
            except Exception as e:stats.append(dict(frame_key=fs[f],month=fs[f][:6],status='failed',reason=type(e).__name__+': '+str(e)))
            if len(stats)%100==0:print(f'EBD targets {len(stats)}/{len(frames)}',flush=True)
    q=pd.DataFrame(stats).sort_values('frame_key');q.to_csv(OUT/'frame_status.csv',index=False)
    pieces=[pd.read_parquet(OUT/'profiles'/(k+'.parquet')) for k in q.loc[q.status.eq('complete'),'frame_key'] if (OUT/'profiles'/(k+'.parquet')).exists()]
    allp=pd.concat(pieces,ignore_index=True) if pieces else pd.DataFrame()
    if len(allp):
        assert allp.profile_id.is_unique
        allp.to_parquet(OUT/'all_candidates.parquet',index=False)
        allp.groupby('date',as_index=False).agg(ebd_target_profiles=('profile_id','size'),preliminary_eligible_profiles=('preliminary_input_eligible','sum')).to_csv(OUT/'date_counts.csv',index=False)
    q.groupby('month',as_index=False).agg(frames=('frame_key','size'),processed_frames=('status',lambda s:int(s.eq('complete').sum())),ebd_target_profiles=('ebd_target_profiles','sum'),preliminary_eligible_profiles=('preliminary_eligible_profiles','sum')).to_csv(OUT/'monthly_counts.csv',index=False)
    summary=dict(planned_frames=len(frames),status_counts=q.status.value_counts().to_dict(),ebd_target_profiles=len(allp),
        preliminary_eligible_profiles=int(allp.preliminary_input_eligible.sum()) if len(allp) else 0,
        candidate_dates=int(allp.date.nunique()) if len(allp) else 0,
        final_cohort=False,sealed_fluxes_read=False,required_next='ACM-COM complete columns, contiguous >=300 m target, accurate SZA and input provenance')
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
