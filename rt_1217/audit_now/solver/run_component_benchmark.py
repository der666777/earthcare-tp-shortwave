"""Input-selected real-aerosol 14-band benchmark, isolated from frozen production.

Full-gas numerical refinement is run BEFORE isolated coefficient suppression.
The independent calculation uses HG aerosol phase functions and the installed
PythonicDISORT (64/128 streams).  This is NOT full-gas or cloud validation.
"""
from pathlib import Path
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse, ast, csv, ctypes, hashlib, json, sys, time, subprocess
import numpy as np
HERE=Path(__file__).resolve().parent
BASE=(Path(__file__).resolve().parents[3]/'outputs/public_model_sensitivity_20260926')
sys.path.insert(0,str(BASE/'model_v2'))
sys.path.insert(0,str(BASE/'validation_v2/dependencies'))
from columns import load_column,split_column
from public_optics import PublicOptics
from experiment import four_scenes,summarize
from solver import solve
from rrtmg_initialization import initialize_rrtmg_sw
from climlab_rrtmg import rrtmg_sw
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def prepare():
    optics=PublicOptics()
    ids={p.stem for p in (Path(__file__).resolve().parents[3]/'outputs/experiment_rerun_20260929/exp4/optical_components').glob('*.npz')}
    rows=list(csv.DictReader((BASE/'numerical_validation_v2/annual_manifest.csv').open(encoding='utf-8')))
    rows=[r for r in rows if r['profile_id'] in ids]
    assert len(rows)==5504
    chosen={};months=sorted({r['month'] for r in rows})
    for i,m in enumerate(months):
        group=sorted((r for r in rows if r['month']==m),key=lambda r:(float(r['retained_tau355']),r['profile_id']))
        q=(.1,.5,.9)[i%3];r=group[int(round(q*(len(group)-1)))];chosen[r['profile_id']]=f'month_{m}_target_tau_quantile_{q}'
    # Selection depends only on input column geometry/optics, never computed flux.
    metrics=[]
    for r in rows:
        c=load_column(r['profile_id']);dz=-np.diff(c['height_level_m'])
        if len(metrics)==0 or True:
            metrics.append(dict(profile_id=r['profile_id'],mu0=float(np.cos(np.deg2rad(c['solar_zenith_deg']))),vis_albedo=float(c['albedo_vis_direct']),cloud_water_path=float(np.sum((c['liquid_water_content_kgm3']+c['ice_water_content_kgm3']+c['rain_water_content_kgm3'])*dz)),target_tau=float(r['retained_tau355'])))
    for key in ('mu0','vis_albedo','cloud_water_path'):
        for side,fun in [('minimum',min),('maximum',max)]:
            r=fun(metrics,key=lambda r:(r[key],r['profile_id']));chosen.setdefault(r['profile_id'],f'{side}_{key}')
    selection=[];lookup={r['profile_id']:r for r in rows};met={r['profile_id']:r for r in metrics}
    for pid,reason in chosen.items():
        r=lookup[pid];selection.append(dict(profile_id=pid,reason=reason,date=r['date'],month=r['month'],bottom=float(r['retained_bottom_m']),top=float(r['retained_top_m']),input_sha256=sha(r['column_file']),**{k:v for k,v in met[pid].items() if k!='profile_id'}))
    write_csv(HERE/'selection.csv',selection)
    protocol=dict(selection_frozen_before_results=True,selection_rule='Twelve months alternating input target-tau q10/q50/q90, plus min/max input mu0, visible direct albedo and cloud/rain water path. No radiative outputs read for selection.',selection=selection,cohort=5504,
      streams=[64,128],stream_tolerance_absolute_wm2=1e-4,
      scope='Real-column aerosol-only 14-band HG scattering; gas and Rayleigh coefficients suppressed only in benchmark process; band solar incident flux calibrated by native incident flux; clouds off.',
      independent_spectroscopy=False,full_gas_independent_validation=False,cloud_validation=False,
      refinement_factors=[1,2,4,8,16],numerical_effect_tolerance_wm2=1e-4,
      thresholds_purpose='Stream and vertical numerical stability only. No physical-accuracy pass threshold is invented for the real-input two-stream versus HG multistream difference.',
      source_sha256={str(p.relative_to(BASE)):sha(p) for p in [BASE/'model_v2/solver.py',BASE/'model_v2/columns.py',BASE/'model_v2/public_optics.py',BASE/'model_v2/experiment.py',BASE/'model_v2/frozen_model.json',BASE/'validation_v2/dependencies/PythonicDISORT/pydisort.py',BASE/'validation_v2/source_audit/_rrtmg_sw.pyf',BASE/'validation_v2/source_audit/rrtmg_sw_taumol.f90',BASE/'validation_v2/source_audit/rrtmg_sw_rad.f90']},script_sha256=sha(__file__),worker_sha256=sha(HERE/'disort_worker.py'))
    (HERE/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    print('Frozen input selection:',len(selection),flush=True)
def compress(tau,ssa,g):
    out=[]
    for t,w,gg in zip(tau,ssa,g):
        if t<=1e-14:continue
        if out and abs(out[-1][1]-w)<1e-12 and abs(out[-1][2]-gg)<1e-12:out[-1][0]+=t
        else:out.append([float(t),float(w),float(gg)])
    return np.array(out,dtype=float).reshape(-1,3)
def independent(tau,ssa,g,mu,ad,af,n,eps=1e-8):
    worker.stdin.write(json.dumps(dict(compact=compress(tau,ssa,g).tolist(),mu=mu,ad=ad,af=af,n=n,eps=eps))+'\n');worker.stdin.flush()
    answer=json.loads(worker.stdout.readline())
    if 'error' in answer:raise RuntimeError(answer['error'])
    return np.array(answer['flux'])
def native_coefficients_off():
    modified=[]
    for modname in [x for x in dir(rrtmg_sw) if x.startswith('rrsw_kg')]:
        module=getattr(rrtmg_sw,modname)
        for name in dir(module):
            if not(name.startswith(('abs','ray','selfref','forref')) or name in ['ka','kb','kao','kbo']):continue
            view=getattr(module,name)
            if not hasattr(view,'ctypes') or view.dtype.kind!='f':continue
            true=np.ctypeslib.as_array(ctypes.cast(view.ctypes.data,ctypes.POINTER(ctypes.c_double)),shape=(view.size,))
            modified.append(dict(module=modname,variable=name,before_sha256=hashlib.sha256(true.tobytes()).hexdigest(),native_double_count=view.size))
            true[:]*=1e-12
    return modified
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--limit',type=int);args=parser.parse_args()
    if args.prepare:prepare();return
    protocol=json.loads((HERE/'protocol.json').read_text());selection=protocol['selection'][:args.limit]
    assert sha(__file__)==protocol['script_sha256'],'Re-freeze protocol after script edits'
    initialize_rrtmg_sw();optics=PublicOptics();start=time.monotonic();ref=[]
    for item in selection:
        original=load_column(item['profile_id']);previous=None
        for factor in protocol['refinement_factors']:
            c=split_column(original,item['bottom'],item['top'],factor);r=summarize(four_scenes(c,optics))
            row=dict(profile_id=item['profile_id'],factor=factor,**{k:r[k] for k in ['F11','F10','F01','F00','effect_cloudy','effect_clear','interaction']})
            row.update(flux_difference_previous=max(abs(row[k]-previous[k]) for k in ['F11','F10','F01','F00']) if previous else None,effect_difference_previous=max(abs(row[k]-previous[k]) for k in ['effect_cloudy','effect_clear','interaction']) if previous else None)
            ref.append(row);previous=row
        print('Full-gas numerical refinement:',item['profile_id'],flush=True)
    write_csv(HERE/'full_gas_numerical_refinement.csv',ref)
    modified=native_coefficients_off()
    assert sha(HERE/'disort_worker.py')==protocol['worker_sha256']
    global worker
    worker=subprocess.Popen([os.environ.get('DISORT_PYTHON',sys.executable),'-X','utf8',str(HERE/'disort_worker.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='utf-8',bufsize=1)
    # A local function clone enables individual-band source selection. The
    # frozen function/file is untouched. Native source flag remains isolvar=-1.
    src=(BASE/'model_v2/solver.py').read_text();tree=ast.parse(src);node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='solve')
    func=ast.get_source_segment(src,node).replace('np.ones(nbnd), np.ones(2)','BAND_WEIGHTS, np.ones(2)')
    namespace={'np':np,'rrtmg_sw':rrtmg_sw,'BAND_WEIGHTS':np.ones(14)};exec(compile(func,'isolated_native_band_wrapper','exec'),namespace);band_solve=namespace['solve']
    rows=[];totals=[];vac=[]
    for j,item in enumerate(selection):
        pid=item['profile_id'];c=split_column(load_column(pid),item['bottom'],item['top'],1)
        # Hard-coded O2 collision continuum is not a coefficient table. A trace
        # positive amount prevents singular mixture interpolation, as in the
        # existing coefficient-off audit. Gas-free approximation is checked.
        c['o2_vmr']=np.full_like(c['o2_vmr'],1e-12);mu=float(np.cos(np.deg2rad(c['solar_zenith_deg'])))
        aero={'full':optics.aerosols(c,target_present=True),'removed':optics.aerosols(c,target_present=False)}
        sums={name:{'rrtmg':np.zeros(4),'disort64':np.zeros(4),'disort128':np.zeros(4),'disort128_eps1e7':np.zeros(4)} for name in aero}
        vacuum=np.zeros(4);native_incident=0.
        for band in range(14):
            namespace['BAND_WEIGHTS']=np.eye(14)[band]
            vis=9<=band<=12;ad=float(c['albedo_vis_direct' if vis else 'albedo_nir_direct']);af=float(c['albedo_vis_diffuse' if vis else 'albedo_nir_diffuse'])
            v=band_solve(c,None);inc=float(v['down'][0]);native_incident+=inc
            va=np.r_[v['up'][[0,-1]],v['down'][[0,-1]]]/inc
            vac.append(dict(profile_id=pid,band=band+16,residual_normalized=float(max(abs(va-np.array([ad,ad,1,1]))))))
            for name,(t,w,g) in aero.items():
                native=band_solve(c,(t,w,g));nr=np.r_[native['up'][[0,-1]],native['down'][[0,-1]]]
                d64=independent(t[:,band],w[:,band],g[:,band],mu,ad,af,64);d128=independent(t[:,band],w[:,band],g[:,band],mu,ad,af,128)
                regularized=bool(np.any((t[:,band]>1e-14)&(w[:,band]>=1-1e-8)))
                alt=independent(t[:,band],w[:,band],g[:,band],mu,ad,af,128,eps=1e-7) if regularized else d128
                delta=nr-d128*inc;cv=(d64-d128)*inc;reg=(alt-d128)*inc
                rows.append(dict(profile_id=pid,state=name,band=band+16,incident_wm2=inc,tau=float(t[:,band].sum()),particle_layers=len(compress(t[:,band],w[:,band],g[:,band])),stream_convergence_max_wm2=float(max(abs(cv))),near_conservative_regularization=regularized,regularization_1e7_vs_1e8_max_wm2=float(max(abs(reg))),max_difference_normalized=float(max(abs(delta))/inc),max_difference_wm2=float(max(abs(delta))),toa_net_difference_wm2=float(-delta[0]+delta[2]),surface_net_difference_wm2=float(-delta[1]+delta[3])))
                sums[name]['rrtmg']+=nr;sums[name]['disort64']+=d64*inc;sums[name]['disort128']+=d128*inc;sums[name]['disort128_eps1e7']+=alt*inc
        for name,q in sums.items():
            for method,flux in q.items():totals.append(dict(profile_id=pid,state=name,method=method,toa_up=float(flux[0]),surface_up=float(flux[1]),toa_down=float(flux[2]),surface_down=float(flux[3]),toa_net=float(flux[2]-flux[0]),surface_net=float(flux[3]-flux[1])))
        write_csv(HERE/'band_metrics.csv',rows);write_csv(HERE/'broadband_fluxes.csv',totals);write_csv(HERE/'vacuum_checks.csv',vac)
        print(f'Real-input particle benchmark: {j+1}/{len(selection)} {pid}',flush=True)
    conv=max(r['stream_convergence_max_wm2'] for r in rows);ref16=[r for r in ref if r['factor']==16]
    effectmax=max(r['effect_difference_previous'] for r in ref16)
    metrics=[]
    for pid in [s['profile_id'] for s in selection]:
        for location in ('toa','surface'):
            d={}
            for method in ('rrtmg','disort64','disort128','disort128_eps1e7'):
                a=next(r for r in totals if r['profile_id']==pid and r['state']=='full' and r['method']==method)
                b=next(r for r in totals if r['profile_id']==pid and r['state']=='removed' and r['method']==method)
                d[method]=a[location+'_net']-b[location+'_net']
            metrics.append(dict(profile_id=pid,location=location,**{k+'_effect_wm2':v for k,v in d.items()},model_difference_wm2=d['rrtmg']-d['disort128'],stream_difference_wm2=d['disort64']-d['disort128'],regularization_difference_wm2=d['disort128_eps1e7']-d['disort128']))
    write_csv(HERE/'target_effect_metrics.csv',metrics)
    worker.stdin.close();worker.wait(timeout=30)
    unchanged={k:sha(BASE/k)==v for k,v in protocol['source_sha256'].items()}
    result=dict(status='completed_component_benchmark_full_gas_independent_blocked',profiles=len(selection),band_cases=len(rows),elapsed_seconds=time.monotonic()-start,
      full_gas_independent_validation=False,gas_spectroscopy_validated=False,cloud_multistream_validation=False,observational_accuracy_validated=False,
      production_files_unchanged=all(unchanged.values()),source_hash_checks=unchanged,protocol_sha256=sha(HERE/'protocol.json'),modified_coefficients_in_isolated_process=modified,
      vacuum_max_residual_normalized=max(r['residual_normalized'] for r in vac),
      stream_convergence_max_wm2=conv,stream_tolerance_wm2=protocol['stream_tolerance_absolute_wm2'],stream_convergence_pass=conv<=protocol['stream_tolerance_absolute_wm2'],
      near_conservative_regularized_band_cases=sum(r['near_conservative_regularization'] for r in rows),regularization_epsilon=1e-8,regularization_comparison_epsilon=1e-7,
      regularization_max_wm2=max(r['regularization_1e7_vs_1e8_max_wm2'] for r in rows),regularization_pass=max(r['regularization_1e7_vs_1e8_max_wm2'] for r in rows)<=1e-4,
      full_gas_refinement_effect_max_8_to_16_wm2=effectmax,full_gas_refinement_effect_pass=effectmax<=protocol['numerical_effect_tolerance_wm2'],
      target_effect_model_max_abs_wm2=max(abs(r['model_difference_wm2']) for r in metrics),target_effect_model_rmse_wm2=float(np.sqrt(np.mean([r['model_difference_wm2']**2 for r in metrics]))),
      target_effect_stream_max_abs_wm2=max(abs(r['stream_difference_wm2']) for r in metrics),
      target_effect_regularization_max_abs_wm2=max(abs(r['regularization_difference_wm2']) for r in metrics),
      target_effect_numerical_stability_pass=max(max(abs(r['stream_difference_wm2']),abs(r['regularization_difference_wm2'])) for r in metrics)<=1e-4,
      accuracy_pass=None,interpretation='No physical validation pass claim. This real-input particle-only HG component comparison cannot certify 1e-3 W/m2 full-gas height-interaction changes.')
    (HERE/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='modified_coefficients_in_isolated_process'},indent=2),flush=True)
if __name__=='__main__':main()
