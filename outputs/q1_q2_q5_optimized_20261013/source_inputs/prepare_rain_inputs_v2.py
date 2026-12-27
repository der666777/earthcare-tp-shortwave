"""Map native CAP rain median-volume diameter to each prepared COM column."""
from pathlib import Path
import json
import h5py
import numpy as np
import pandas as pd
from scipy.special import gammaincinv

HERE=Path(__file__).resolve().parent
OUT=HERE/'rain_v2'
RATIO=4./gammaincinv(9.,.5)

def main():
    (OUT/'columns').mkdir(parents=True,exist_ok=True)
    sources=pd.read_csv(HERE/'annual/annual_source_universe.csv').set_index('frame_key')
    p=pd.read_parquet(HERE/'annual/com_columns/profile_audit.parquet');p=p[p.input_column_eligible]
    rain_ids=[]
    for item in p.itertuples():
        with np.load(item.column_file) as arr:
            if np.any(arr['rain_water_content_kgm3']>0):rain_ids.append(item.profile_id)
    p=p[p.profile_id.isin(rain_ids)]
    rows=[]
    for key,group in p.groupby('frame_key'):
        with h5py.File(sources.loc[key,'cap_path']) as f:
            g=f['ScienceData'];time=g['time'][:]+946684800
            for item in group.itertuples():
                with np.load(item.column_file) as a:
                    h=a['height_layer_m'];water=a['rain_water_content_kgm3'];t=float(a['profile_time_unix_s']);dz=-np.diff(a['height_level_m'])
                j=int(np.argmin(abs(time-t)))
                assert abs(time[j]-t)<=.2
                ch=np.asarray(g['height'][j]);cw=np.asarray(g['rain_water_content'][j]);dmv=np.asarray(g['rain_median_volume_diameter'][j])
                ix=np.flatnonzero(np.isfinite(ch+cw+dmv)&(abs(ch)<1e30)&(cw>0)&(cw<1e30)&(dmv>0)&(dmv<1e30))
                radius=np.full(len(h),np.nan);offset=np.full(len(h),np.nan)
                for k in np.flatnonzero(water>0):
                    if len(ix):
                        jj=ix[np.argmin(abs(ch[ix]-h[k]))];offset[k]=ch[jj]-h[k]
                        if abs(offset[k])<=150:radius[k]=dmv[jj]*RATIO
                    rows.append(dict(profile_id=item.profile_id,com_layer=int(k),rain_water_path_kgm2=float(water[k]*dz[k]),height_offset_m=float(offset[k]),radius_m=float(radius[k]),matched=bool(np.isfinite(radius[k]))))
                np.savez_compressed(OUT/'columns'/(item.profile_id+'.npz'),rain_effective_radius_m=radius,cap_height_offset_m=offset)
    q=pd.DataFrame(rows);q.to_csv(OUT/'alignment.csv',index=False)
    summary=dict(rain_profiles=int(q.profile_id.nunique()),rain_layers=len(q),unmatched_layers=int((~q.matched).sum()),unmatched_profiles=int(q.loc[~q.matched,'profile_id'].nunique()),radius_range_um=[float(q.radius_m.min()*1e6),float(q.radius_m.max()*1e6)],radius_below_25um_layers=int((q.radius_m<25e-6).sum()),re_per_dmv=float(RATIO),distribution='n(D) proportional to D^5 exp(-D/theta); ecRad public rain gamma shape=5',fluxes_read=False)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
