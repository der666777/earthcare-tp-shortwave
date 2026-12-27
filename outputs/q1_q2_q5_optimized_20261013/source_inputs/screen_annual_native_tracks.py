"""Screen native TC tracks without BMA domains, quality or flux values.

NOAA fractional-year solar geometry is only a conservative acquisition screen.
Final solver solar geometry remains a separate validation requirement.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys
import time

import h5py
import numpy as np
import pandas as pd
from shapely.geometry import shape
from shapely.ops import unary_union
from shapely import contains_xy

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[3]
OUT = HERE / 'annual/native_screen'
START = pd.Timestamp('2024-12-01', tz='UTC').timestamp()
END = pd.Timestamp('2025-12-01', tz='UTC').timestamp()
BOUNDARY = ROOT / 'data/boundaries/tibetan_plateau_official_20260905/Zhang2021_WGS84/TPboundaryPolygon_WGS84.geojson'
POLY = unary_union([shape(f['geometry']) for f in json.loads(BOUNDARY.read_text(encoding='utf-8'))['features']])


def read(ds, sl=...):
    a = np.asarray(ds[sl], dtype=float)
    for name in ('_FillValue', 'missing_value'):
        for val in np.atleast_1d(ds.attrs.get(name, [])):
            a[a == float(val)] = np.nan
    a[np.abs(a) > 1e30] = np.nan
    return a


def solar_zenith(unix_s, latitude, longitude):
    """NOAA solareqns.PDF, UTC, no atmospheric refraction correction."""
    utc = pd.to_datetime(unix_s, unit='s', utc=True)
    hour = np.mod(unix_s, 86400) / 3600
    days = np.where(utc.is_leap_year, 366, 365)
    gamma = 2*np.pi/days * (utc.dayofyear.to_numpy()-1+(hour-12)/24)
    eq = 229.18*(.000075+.001868*np.cos(gamma)-.032077*np.sin(gamma)-.014615*np.cos(2*gamma)-.040849*np.sin(2*gamma))
    dec = .006918-.399912*np.cos(gamma)+.070257*np.sin(gamma)-.006758*np.cos(2*gamma)+.000907*np.sin(2*gamma)-.002697*np.cos(3*gamma)+.00148*np.sin(3*gamma)
    ha = np.deg2rad((hour*60+eq+4*longitude)/4-180)
    lat = np.deg2rad(latitude)
    return np.rad2deg(np.arccos(np.clip(np.sin(lat)*np.sin(dec)+np.cos(lat)*np.cos(dec)*np.cos(ha), -1, 1)))


def process(row):
    key = row['frame_key']
    output = OUT / 'profiles' / (key+'.parquet')
    with h5py.File(row['tc_path']) as f:
        g = f['ScienceData']
        t = read(g['time'])+946684800
        lat, lon = read(g['latitude']), read(g['longitude'])
        inside = np.isfinite(t+lat+lon) & (t>=START) & (t<END) & contains_xy(POLY, lon, lat)
        ix0 = np.flatnonzero(inside)
        sza0 = solar_zenith(t[ix0],lat[ix0],lon[ix0])
        take = ix0[sza0<85.5]  # guard band protects near-threshold acquisition
        stats = dict(frame_key=key, month=key[:6], roi_profiles=len(ix0), acquisition_day_profiles=len(take), cloudy_profiles=0, status='ok')
        if not len(take):
            return stats
        sl = slice(int(take.min()), int(take.max())+1)
        get = lambda n: read(g[n],sl)[take-take.min()]
        h, elev = get('height'), get('elevation')
        edges = np.concatenate([h[:,:1]+(h[:,:1]-h[:,1:2])/2,(h[:,:-1]+h[:,1:])/2,h[:,-1:]+(h[:,-1:]-h[:,-2:-1])/2],axis=1)
        lo, hi = np.minimum(edges[:,:-1],edges[:,1:]),np.maximum(edges[:,:-1],edges[:,1:])
        valid = np.isfinite(h)&(h>elev[:,None])&(hi>lo)&(hi-lo<2000)
        cp, cd = get('CPR_target_classification'),get('CPR_detection_status')
        at, q = get('ATLID_target_classification'),get('quality_status')
        radar = np.isin(cp,[2,3,9])&np.isin(cd,[5,6,8,9])&valid
        lidar = np.isin(at,[1,2,3])&np.isin(q,[2,3])&valid
        liquid=(radar&np.isin(cp,[2,3]))|(lidar&np.isin(at,[1,2]))
        ice=(radar&(cp==9))|(lidar&(at==3))
        records=[]
        for k,j in enumerate(take):
            indices=np.flatnonzero(radar[k]|lidar[k])
            groups=[a for a in np.split(indices,np.flatnonzero(np.diff(indices)>1)+1) if len(a)>=2]
            if not groups: continue
            bottom_group=min(groups,key=lambda a:float(np.min(lo[k,a])))
            top_group=max(groups,key=lambda a:float(np.max(hi[k,a])))
            phase='mixed' if liquid[k,top_group].any() and ice[k,top_group].any() else ('liquid' if liquid[k,top_group].any() else 'ice')
            records.append(dict(profile_id=key+'_'+str(j),frame_key=key,date=key[:8],profile_index=int(j),
                time=float(t[j]),lat=float(lat[j]),lon=float(lon[j]),elevation_m=float(elev[k]),
                cloud_top_m=float(hi[k,top_group].max()), lowest_cloud_top_m=float(hi[k,bottom_group].max()),
                cloud_layer_count=len(groups),upper_cloud_phase=phase,
                cap_local=bool(row['cap_local']),xmet_local=bool(row['xmet_local']),reserved_date=bool(row['reserved_date'])))
        if records:
            p=pd.DataFrame(records)
            p['solar_zenith_screen_deg']=solar_zenith(p.time.to_numpy(),p.lat.to_numpy(),p.lon.to_numpy())
            p['sza_main_provisional']=p.solar_zenith_screen_deg<80
            p['sza_near_cutoff']=((p.solar_zenith_screen_deg-80).abs()<=.5)|((p.solar_zenith_screen_deg-85).abs()<=.5)
            p.to_parquet(output,index=False)
            stats.update(cloudy_profiles=len(p),upper_vs_lowest_top_different_profiles=int((p.cloud_top_m-p.lowest_cloud_top_m>1).sum()),
                near_sza_cutoff_profiles=int(p.sza_near_cutoff.sum()))
        return stats


def main():
    (OUT/'profiles').mkdir(parents=True,exist_ok=True)
    src=pd.read_csv(HERE/'annual/annual_source_universe.csv').fillna('')
    rows=[]; start=time.monotonic()
    with ThreadPoolExecutor(max_workers=3) as ex:
        futures={ex.submit(process,r):r['frame_key'] for r in src.to_dict('records')}
        for future in as_completed(futures):
            try: rows.append(future.result())
            except Exception as exc: rows.append(dict(frame_key=futures[future],month=futures[future][:6],status='failed',reason=type(exc).__name__+': '+str(exc)))
            if len(rows)%100==0:print(f'native TC {len(rows)}/{len(src)}',flush=True)
    result=pd.DataFrame(rows).sort_values('frame_key')
    result.to_csv(OUT/'frame_screen.csv',index=False)
    ready=result[result.cloudy_profiles.fillna(0)>0]
    queue=src.merge(ready[['frame_key','cloudy_profiles']],on='frame_key',validate='one_to_one')
    queue.to_csv(OUT/'cloudy_frame_inputs.csv',index=False)
    monthly=result.groupby('month',as_index=False).agg(source_frames=('frame_key','size'),roi_profiles=('roi_profiles','sum'),
        acquisition_day_profiles=('acquisition_day_profiles','sum'),cloudy_profiles=('cloudy_profiles','sum'))
    monthly['cloudy_frames']=monthly.month.map(ready.groupby('month').size()).fillna(0).astype(int)
    monthly.to_csv(OUT/'monthly_screen.csv',index=False)
    summary=dict(source_frames=len(src),completed_frames=int(result.status.eq('ok').sum()),failed_frames=int(result.status.eq('failed').sum()),
        cloudy_frames=len(ready),cloudy_profiles=int(ready.cloudy_profiles.sum()),
        cloudy_frames_missing_ebd=int((~queue.ebd_local).sum()),
        solar_screen='NOAA fractional-year approximation, acquisition SZA<85.5; final SZA pending',
        primary_cloud_reference='uppermost resolved cloud layer, >=2 consecutive TC bins',
        legacy_cloud_reference='lowest cloud top retained as diagnostic, not primary annual target',
        sealed_radiative_fluxes_read=False,bma_used=False,elapsed_seconds=time.monotonic()-start,
        source_sha256=hashlib.sha256((HERE/'annual/annual_source_universe.csv').read_bytes()).hexdigest())
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2));print(monthly.to_string(index=False))


if __name__=='__main__':main()
