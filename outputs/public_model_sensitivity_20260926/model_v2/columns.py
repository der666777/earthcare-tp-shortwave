"""Conservative layer partitioning, explicitly resolving target boundaries."""
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parents[1]

def load_column(profile_id):
    with np.load(HERE/'annual/com_columns/columns'/(profile_id+'.npz')) as f:
        col={k:(np.asarray(f[k],dtype=float) if f[k].dtype.kind=='f' else np.asarray(f[k])) for k in f.files}
    rain=np.zeros(len(col['height_layer_m']))
    if np.any(col['rain_water_content_kgm3']>0):
        with np.load(HERE/'rain_v2/columns'/(profile_id+'.npz')) as f:rain=f['rain_effective_radius_m'].copy()
    col['rain_effective_radius_m']=rain
    return col

def split_column(col,bottom,top,refinement=1):
    z=np.asarray(col['height_level_m']);n=len(z)-1
    out={k:np.asarray(v).copy() for k,v in col.items() if np.asarray(v).ndim==0}
    indices=[];levels=[float(z[0])];fractions=[]
    for j in range(n):
        cuts=np.linspace(z[j],z[j+1],refinement+1)
        if col['target_fraction'][j]>0:
            cuts=np.unique(np.r_[cuts,[b for b in (bottom,top) if z[j+1]<b<z[j]]])[::-1]
        for a,b in zip(cuts[:-1],cuts[1:]):
            indices.append(j);levels.append(float(b));fractions.append(((z[j]-a)/(z[j]-z[j+1]),(z[j]-b)/(z[j]-z[j+1])))
    index=np.array(indices);za=np.array(levels);f=np.array(fractions)
    for key,value in col.items():
        a=np.asarray(value)
        if a.shape==(n,):out[key]=a[index].copy()
    # Both pressure and temperature endpoints match the original boundaries.
    logs=np.log(col['pressure_level_pa'])
    ptop=np.exp(logs[index]+f[:,0]*(logs[index+1]-logs[index]))
    pbot=np.exp(logs[index]+f[:,1]*(logs[index+1]-logs[index]))
    out['pressure_level_pa']=np.r_[ptop,pbot[-1]]
    out['pressure_layer_pa']=(pbot-ptop)/np.log(pbot/ptop)
    temp=col['temperature_level_k']
    ttop=temp[index]+f[:,0]*(temp[index+1]-temp[index]);tbottom=temp[index]+f[:,1]*(temp[index+1]-temp[index])
    out['temperature_level_k']=np.r_[ttop,tbottom[-1]]
    out['height_level_m']=za;out['height_layer_m']=(za[:-1]+za[1:])/2
    dz=-np.diff(za)
    overlap=np.maximum(0,np.minimum(za[:-1],top)-np.maximum(za[1:],bottom))
    overlap[col['target_fraction'][index]<=0]=0
    out['target_overlap_m']=overlap;out['target_fraction']=overlap/dz
    for name in ['aerosol_extinction_per_m','liquid_water_content_kgm3','ice_water_content_kgm3','rain_water_content_kgm3']:
        assert np.isclose(np.sum(out[name]*dz),np.sum(col[name]*-np.diff(z)),rtol=1e-12,atol=1e-12),name
    reference_overlap=np.maximum(0,np.minimum(z[:-1],top)-np.maximum(z[1:],bottom))
    reference_overlap[col['target_fraction']<=0]=0
    assert np.isclose(np.sum(out['aerosol_extinction_per_m']*overlap),np.sum(col['aerosol_extinction_per_m']*reference_overlap),rtol=1e-9,atol=1e-12)
    return out
