"""Four-scene paired calculation; no native radiative products are read."""
import numpy as np
from public_optics import PublicOptics,VARIANTS
from solver import solve

def four_scenes(col,optics,variant='baseline'):
    settings=VARIANTS[variant]
    full=optics.aerosols(col,settings['sulfate_index'],True)
    removed=optics.aerosols(col,settings['sulfate_index'],False)
    clouds=optics.clouds(col,col['rain_effective_radius_m'],**{k:v for k,v in settings.items() if k!='sulfate_index'})
    result={}
    for label,aero,cloud_on in [('11',full,True),('10',removed,True),('01',full,False),('00',removed,False)]:
        result[label]=solve(col,aero,clouds=cloud_on,cloud_optics=clouds if cloud_on else None)
    return result

def summarize(result):
    out={}
    for scene,r in result.items():
        net=r['down']-r['up']
        out['F'+scene]=float(net[0]);out['surface_net_'+scene]=float(net[-1])
        out['toa_down_'+scene]=float(r['down'][0]);out['toa_up_'+scene]=float(r['up'][0])
        out['heating_finite_'+scene]=bool(np.isfinite(r['heating_k_day']).all())
        out['heating_interior_closure_'+scene]=r['heating_interior_closure_k_day']
        out['top_layer_flux_divergence_'+scene]=r['top_layer_flux_divergence_k_day']
        if not out['heating_finite_'+scene] or r['heating_interior_closure_k_day']>1e-7:raise ValueError('Native interior heating closure failed')
        if not all(np.isfinite(r[k]).all() for k in ['down','up']):raise ValueError('Nonfinite flux')
        if r['down'][0]<-1e-5 or r['up'][0]<-1e-5 or r['up'][0]>r['down'][0]+1e-5:raise ValueError('TOA passive flux bound failed')
    out['effect_cloudy']=out['F11']-out['F10']
    out['effect_clear']=out['F01']-out['F00']
    out['interaction']=out['effect_cloudy']-out['effect_clear']
    return out

def refinement_errors(a,b):
    return max(abs(a['F'+s]-b['F'+s]) for s in ['11','10','01','00']),max(abs(a[k]-b[k]) for k in ['effect_cloudy','effect_clear','interaction'])
