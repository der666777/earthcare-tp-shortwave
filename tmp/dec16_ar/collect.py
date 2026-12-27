"""Check and package precomputed profile-level summaries and perturbations."""
from pathlib import Path
import numpy as np,pandas as pd,json
from concurrent.futures import ThreadPoolExecutor
p=Path(__file__).resolve().parent/'data'
x=pd.read_csv(p/'profiles.csv')
o=Path('outputs')
k=o/'comment_revision_20261210/diagnostics'
r=o/'print_revision_20261114'
G=o/'q2_literature_v2_run_20261014/m3_revision1/M3'
s=Path('tmp/nov19_strict_vertical/data')
t=pd.read_csv(k/'per_column_layer_perturbation_intervals.csv').set_index('profile_id').loc[x.profile_id]
def collect(profile_id):
    with np.load(k/'layer_ensemble'/(profile_id+'.npz')) as w, np.load(r/'mc_profiles'/(profile_id+'.npz')) as f:
        l=w['layers']
        eff=f['effects']
        assert w['factor']==f['factor']
        assert abs(l.sum(1)-eff[:,2]).max()<1e-7
        assert abs(eff[:,0]-eff[:,1]-eff[:,2]).max()<1e-7
        return np.column_stack([eff[:,0],l]),f['factor']
with ThreadPoolExecutor(max_workers=4) as ex:a,fac=zip(*ex.map(collect,x.profile_id))
a=np.stack(a)
assert a.shape==(2883,200,4)
mc=pd.read_csv(r/'source/mc_columns.csv').set_index('profile_id').loc[x.profile_id]
for j,v in enumerate(['toa','above','within','below']):
    for pr in [.025,.975]:
        vals=mc['q025' if pr==.025 else 'q975'] if j==0 else t[v+'_'+str(pr)]
        assert np.allclose(np.quantile(a[:,:,j],pr,axis=1),vals)
assert np.isfinite(a).all()
np.savez_compressed(p/'draws.npz',profile_id=x.profile_id.to_numpy(str),delta=a,variables=['toa','above','within','below'],grid_factor=np.array(fac))
print('draws',a.shape,flush=True)
y=pd.read_csv(o/'similar_net_effect_20261112/source/all_columns_with_partitions.csv')
assert (y.date_weight-(1/(288*y.groupby('date').profile_id.transform('size')))).abs().max()<1e-12
cols='profile_id date date_weight strict atl_support_status D D_fine native_sign above within below'.split()
y[cols].to_csv(p/'selection.csv',index=False)
for key in ['strict_factorial_columns','strict_optical_perturbations','strict_vertical_profiles','strict_boundary_means','strict_threshold_curves']:
    pd.read_csv(s/(key+'.csv')).to_csv(p/(key+'.csv'),index=False)
v=np.load(s/'strict_refined_cache.npz')
assert np.array_equal(x.profile_id,v['profile_id'])
np.savez_compressed(p/'height.npz',profile_id=v['profile_id'],height_km=np.arange(2.125,16,.25),delta_H=v['values'][:,5],delta_F=v['values'][:,4])
bma=pd.read_csv(o/'supplemental_radiation_experiments_20261007/bbr/domain_support_audit.csv')
bma[['domain_id','date','selected_along_coverage','valid_model_along_coverage','upward_residual_wm2','domain_observation_high']].to_csv(p/'domains.csv',index=False)
gc=[]
for row in x.itertuples():
    src=G/'profiles'/(row.profile_id+'.json')
    if not src.is_file():continue
    j=json.loads(src.read_text())
    with np.load(G/'flux_profiles'/(row.profile_id+'_fine.npz')) as f:
        z=f['height_level_m']
        u=np.argmin(abs(z-row.target_top_m));v=np.argmin(abs(z-row.target_bottom_m))
        if max(abs(z[u]-row.target_top_m),abs(z[v]-row.target_bottom_m))>1e-6: continue
        for step in ['-0.05','+0.00','+0.05']:
            key='g'+step+'_s1'
            if key not in j['precision_results']:continue
            state=j['precision_results'][key]
            on=state['flux_on'];off=state['flux_off']
            delta=f[on+'_down']-f[on+'_up']-f[off+'_down']+f[off+'_up']
            assert abs(delta[0]-state['toa_D'])<1e-7
            above,within,below=-np.diff(delta[[0,u,v,-1]])
            gc.append(dict(profile_id=row.profile_id,dg=float(step),toa=delta[0],above=above,within=within,below=below,delta_to_ref=delta[0]-row.D_fine))
gc=pd.DataFrame(gc)
print(gc.groupby('dg').agg({'within':['size','min'],'below':['min','max'],'delta_to_ref':['min','max']}))
gc.to_csv(p/'asymmetry.csv',index=False)
print('complete')