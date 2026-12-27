"""Real frozen RRTMG absorption/albedo pilot, with per-profile checkpoints."""
from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import sys,csv,json,time,hashlib,traceback
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'q2';OUT.mkdir(exist_ok=True);(OUT/'profiles').mkdir(exist_ok=True)
BASE=(Path(__file__).resolve().parents[2]/'outputs/public_model_sensitivity_20260926')
sys.path.insert(0,str(BASE/'model_v2'))
from fresh_columns import load_column,split_column
from public_optics import PublicOptics,VARIANTS
from solver import solve
from experiment import summarize
from rrtmg_initialization import initialize_rrtmg_sw
OPTICS=None
ALBEDOS=['albedo_vis_direct','albedo_vis_diffuse','albedo_nir_direct','albedo_nir_diffuse']
PRIMARY=[(1.,0.),(1.2,0.),(1.,.05),(1.2,.05)]


def key(s,a):return f'{s:.1f}_{a:+.2f}'


def initialize():
    global OPTICS
    initialize_rrtmg_sw(1004.);OPTICS=PublicOptics()


from q1_io import write_json


def get_metrics(result):
    summarize(result) # validates finite/passive TOA and native heating closure
    out={}
    for scene,r in result.items():
        net=r['down']-r['up'];out['toa_'+scene]=float(net[0]);out['sfc_'+scene]=float(net[-1]);out['atm_'+scene]=float(net[0]-net[-1])
    for loc in ('toa','sfc','atm'):
        out[loc+'_D']=out[loc+'_11']-out[loc+'_10']
        out[loc+'_D0']=out[loc+'_01']-out[loc+'_00']
        out[loc+'_I']=out[loc+'_D']-out[loc+'_D0']
    for diag in ('D','D0','I'):
        if abs(out['atm_'+diag]-out['toa_'+diag]+out['sfc_'+diag])>1e-9:raise ValueError('Energy diagnostic identity')
    return out


def evaluate(col):
    results={};actual_solves=0;max_target_tau_err=0.;max_g_err=0.
    for variant,setting in VARIANTS.items():
        full=OPTICS.aerosols(col,setting['sulfate_index'],True)
        removed=OPTICS.aerosols(col,setting['sulfate_index'],False)
        target_tau=full[0]-removed[0]
        cloud=OPTICS.clouds(col,col['rain_effective_radius_m'],**{k:v for k,v in setting.items() if k!='sulfate_index'})
        states=[(s,a) for s in (.8,1.,1.2) for a in (-.05,0.,.05)] if variant=='baseline' else PRIMARY
        background_cache={}
        for s,offset in states:
            c={k:np.asarray(v).copy() for k,v in col.items()}
            for alb in ALBEDOS:
                c[alb]=np.asarray(float(col[alb])+offset)
                if not 0<=float(c[alb])<=1:raise ValueError('Albedo infeasible without clipping')
            wt=1.-s*(1.-full[1]);active=target_tau>0
            if np.any((wt[active]<0)|(wt[active]>1)):raise ValueError('Target SSA infeasible without clipping')
            # Keep the layer's original background aerosol scattering moments.
            changed_scatter=removed[0]*removed[1]+target_tau*wt
            total_w=np.divide(changed_scatter,full[0],out=np.zeros_like(full[0]),where=full[0]>0)
            aerosols=(full[0].copy(),total_w,full[2].copy())
            max_target_tau_err=max(max_target_tau_err,float(np.max(abs(aerosols[0]-full[0]))))
            max_g_err=max(max_g_err,float(np.max(abs(aerosols[2]-full[2]))))
            if offset not in background_cache:
                background_cache[offset]={'10':solve(c,removed,clouds=True,cloud_optics=cloud),'00':solve(c,removed,clouds=False)};actual_solves+=2
            result={'11':solve(c,aerosols,clouds=True,cloud_optics=cloud),'01':solve(c,aerosols,clouds=False),**background_cache[offset]};actual_solves+=2
            results[variant+'|'+key(s,offset)]=get_metrics(result)
        # Particle g is equal for target and background within a class layer;
        # mixture g therefore stays fixed. Every layer/class is inherited.
    return results,dict(actual_solves=actual_solves,tau_unchanged_max=max_target_tau_err,g_unchanged_max=max_g_err)


def assess(a,b):
    flux=0.;diagnostic=0.;paired=0.
    for name,values in a.items():
        variant,state=name.split('|');base=variant+'|'+key(1.,0.)
        for loc in ('toa','sfc','atm'):
            for diag in ('D','D0','I'):
                k=loc+'_'+diag;diagnostic=max(diagnostic,abs(values[k]-b[name][k]));paired=max(paired,abs((values[k]-a[base][k])-(b[name][k]-b[base][k])))
            for scene in ('11','10','01','00'):flux=max(flux,abs(values[loc+'_'+scene]-b[name][loc+'_'+scene]))
    return dict(absolute_flux_max=flux,diagnostic_max=diagnostic,paired_change_max=paired)


def process(row,design_sha):
    dest=OUT/'profiles'/(row['profile_id']+'.json')
    if dest.exists():
        prior=json.loads(dest.read_text(encoding='utf-8'))
        if prior.get('design_sha')==design_sha:return prior
        raise ValueError('Refuse checkpoint from changed design')
    start=time.monotonic();record=dict(profile_id=row['profile_id'],date=row['date'],month=row['month'],input_phase=row['input_phase'],design_sha=design_sha,status='running',history=[])
    try:
        original=load_column(row['profile_id']);first=max(2,int(row['main_refinement_factor']));factors=[];f=first
        while f<=32:factors.append(f);f*=2
        if len(factors)<2:factors.append(first*2)
        prior=None;converged=False
        for factor in factors:
            col=split_column(original,float(row['target_bottom_m']),float(row['target_top_m']),factor)
            current,checks=evaluate(col);errors=assess(prior,current) if prior else None
            record['history'].append(dict(factor=factor,layers=len(col['height_layer_m']),errors=errors,checks=checks))
            if errors and errors['absolute_flux_max']<=.1 and errors['diagnostic_max']<=.05 and errors['paired_change_max']<=.05:converged=True;break
            prior=current
        fine=split_column(original,float(row['target_bottom_m']),float(row['target_top_m']),factor*2)
        precision,precision_checks=evaluate(fine)
        record.update(status='complete' if converged else 'numerical_convergence_failed',convergence_pass=converged,
                      refinement_factor=factor,precision_factor=factor*2,results=current,precision_results=precision,
                      extra_grid_errors=assess(current,precision),precision_checks=precision_checks)
    except Exception as e:record.update(status='failed',error=repr(e),traceback=traceback.format_exc())
    record['seconds']=time.monotonic()-start;write_json(dest,record);return record


def main():
    design=json.loads((ROOT/'design_frozen.json').read_text(encoding='utf-8'))
    with (ROOT/'q2_pilot_selection.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    implementation_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    design_sha=hashlib.sha256((ROOT/'design_frozen.json').read_bytes()+implementation_sha.encode()).hexdigest()
    write_json(OUT/'run_manifest.json',dict(design_sha=design_sha,implementation_sha=implementation_sha,profiles=len(rows),workers=2,
                                         python=sys.executable,states_per_profile=33,variants=VARIANTS,
                                         albedo_interface=ALBEDOS,physics='Frozen complete-gas 1D RRTMG SW, no native RT products fitted',design=design))
    done=[];t=time.monotonic()
    with ProcessPoolExecutor(max_workers=2,initializer=initialize) as pool:
        tasks={pool.submit(process,r,design_sha):r['profile_id'] for r in rows}
        for future in as_completed(tasks):
            result=future.result();done.append(result)
            write_json(OUT/'status.json',dict(completed=len(done),planned=len(rows),complete=sum(r['status']=='complete' for r in done),failed=sum(r['status']!='complete' for r in done),elapsed_seconds=time.monotonic()-t))
            print('Q2',len(done),'/',len(rows),result['profile_id'],result['status'],round(result['seconds'],1),'s',flush=True)
    write_json(OUT/'final_status.json',dict(completed=len(done),planned=len(rows),complete=sum(r['status']=='complete' for r in done),failed=sum(r['status']!='complete' for r in done),elapsed_seconds=time.monotonic()-t))


if __name__=='__main__':main()
