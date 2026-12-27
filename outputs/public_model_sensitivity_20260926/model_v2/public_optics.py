"""Public conditional optics, with all out-of-table assumptions explicit."""
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE/'model'))
from heteac_band_optics import class_band_properties,CLASS_TO_TYPE

def mix(parts):
    tau=sum(p[0] for p in parts)
    scatter=sum(p[0]*p[1] for p in parts)
    sg=sum(p[0]*p[1]*p[2] for p in parts)
    sf=sum(p[0]*p[1]*p[3] for p in parts)
    divide=lambda a,b:np.divide(a,b,out=np.zeros_like(a),where=b>0)
    return tau,divide(scatter,tau),divide(sg,scatter),divide(sf,scatter)

def sample_table(radius,water,dz,grid,ext,ssa,asy,forward=None,boundary='inverse_radius'):
    active=water>0
    if np.any(active&(~np.isfinite(radius)|(radius<=0))):raise ValueError('Missing active-particle radius')
    r=np.where(active,radius,grid[0]);bounded=np.clip(r,grid[0],grid[-1])
    interp=lambda x:np.array([np.interp(bounded,grid,row) for row in x]).T
    e=interp(ext)
    if boundary=='inverse_radius':e*= (bounded/r)[:,None]
    elif boundary!='endpoint':raise ValueError('Unknown radius boundary')
    s=interp(ssa);g=interp(asy)
    f=interp(forward) if forward is not None else g*g
    return e*(water*dz)[:,None],s,g,f

class PublicOptics:
    def __init__(self):
        self.aerosol=class_band_properties('nrl2')
        self.cloud=dict(np.load(HERE/'cloud_v2/cloud_tables_v2.npz'))
        self.sulfate=dict(np.load(HERE/'optics_v2/sulfate_public_bands.npz'))
        self.rain=dict(np.load(HERE/'rain_v2/public_rain_optics_bands.npz'))

    def aerosols(self,col,sulfate_index=0,target_present=True):
        ext=np.asarray(col['aerosol_extinction_per_m']);cls=np.asarray(col['aerosol_classification']).astype(int)
        dz=-np.diff(col['height_level_m']);n=len(dz)
        if np.any(~np.isfinite(ext)) or np.any(ext<0):raise ValueError('Invalid aerosol extinction')
        tau=np.zeros((n,14));ssa=tau.copy();g=tau.copy()
        fraction=1. if target_present else 1.-np.asarray(col['target_fraction'])
        if np.any(np.asarray(fraction)<-1e-10):raise ValueError('Invalid target fraction')
        for c in np.unique(cls):
            use=cls==c
            if not np.any(ext[use]>0):continue
            if c in CLASS_TO_TYPE:ratio,w,gg=self.aerosol[CLASS_TO_TYPE[c]]
            elif c in (7,26):
                ratio=self.sulfate['band_extinction_ratio'][sulfate_index];w=self.sulfate['band_ssa'][sulfate_index];gg=self.sulfate['band_asymmetry'][sulfate_index]
            else:raise ValueError(f'Unsupported positive aerosol class {c}')
            removed=np.broadcast_to(fraction,(n,))[use]
            tau[use]=ext[use,None]*dz[use,None]*removed[:,None]*ratio[None,:];ssa[use]=w;g[use]=gg
        return tau,ssa,g

    def clouds(self,col,rain_radius,ice='rough',boundary='inverse_radius',rain_scale=1.,liquid='extended'):
        dz=-np.diff(col['height_level_m']);tab=self.cloud
        parts=[]
        for phase,prefix in [('liquid','liquid'),('ice','ice_'+ice)]:
            radius=col[phase+'_effective_radius_m']
            if phase=='liquid' and liquid=='public_endpoint':radius=np.clip(radius,1e-6,50e-6)
            parts.append(sample_table(radius,col[phase+'_water_content_kgm3'],dz,tab[prefix+'_radius_m'],tab[prefix+'_ext'],tab[prefix+'_ssa'],tab[prefix+'_asy'],tab.get(prefix+'_forward'),boundary))
        water=col['rain_water_content_kgm3']
        if np.any(water>0):
            t=self.rain
            parts.append(sample_table(rain_radius*rain_scale,water,dz,t['radius'],t['ext'],t['ssa'],t['asy'],t.get('forward'),boundary))
        return mix(parts)

VARIANTS={
    'baseline':dict(ice='rough',boundary='inverse_radius',rain_scale=1.,sulfate_index=0),
    'boundary_endpoint':dict(ice='rough',boundary='endpoint',rain_scale=1.,sulfate_index=0),
    'ice_smooth':dict(ice='smooth',boundary='inverse_radius',rain_scale=1.,sulfate_index=0),
    'sulfate_alternative':dict(ice='rough',boundary='inverse_radius',rain_scale=1.,sulfate_index=1),
    'rain_half_radius':dict(ice='rough',boundary='inverse_radius',rain_scale=.5,sulfate_index=0),
    'rain_double_radius':dict(ice='rough',boundary='inverse_radius',rain_scale=2.,sulfate_index=0),
    'liquid_public_endpoint':dict(ice='rough',boundary='inverse_radius',rain_scale=1.,sulfate_index=0,liquid='public_endpoint'),
}
