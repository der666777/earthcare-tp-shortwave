from pathlib import Path
import pandas as pd, numpy as np,json
o=Path('outputs')
s=Path(__file__).resolve().parent/'data'
p=o/'supplemental_radiation_experiments_20261007'
a=pd.read_csv(o/'print_revision_20261114/source/official_comparison_columns.csv')
print('rt',len(a),a.date.nunique(),a.official_path.nunique(),a.official_path.map(lambda v:Path(v).name[4:8]).value_counts().to_dict())
a['file']=a.official_path.map(lambda v:Path(v).name)
a=a[['profile_id','date','date_weight','rt_quality','file','time_error_s','distance_km','height_error_m','common_toa_down','official_toa_down','incident_scale']+[f'{c}_{h}_net' for c in ['official','local','common','aligned'] for h in ['toa','sfc']]]
assert len(a)==5267
a.to_csv(s/'acm_rt.csv',index=False)
v=pd.read_csv(p/'solver_validation/broadband_comparison_metrics.csv')
v[v.channel.str.endswith('_net')].to_csv(s/'solver.csv',index=False)
t=pd.read_csv(p/'bbr/matched_columns.csv');u=t[t.point_primary==True].copy()
print('bma',len(u),u.date.nunique(),u.source_bma.nunique(),u.bma_baseline.value_counts().to_dict())
print('max unscaled',abs(u.upward_residual_wm2-(u.model_toa_up_wm2-u.bbr_sw_effective_flux_wm2)).max())
u['file']=u.source_bma.map(lambda v:Path(v).name)
u[['profile_id','date','file','time_offset_s','distance_km','sza_difference_deg','bbr_sw_quality','bbr_overall_quality','sza_bma_nadir_deg','upward_residual_wm2']].to_csv(s/'bma_points.csv',index=False)
c=pd.read_csv(o/'q2_literature_v2_run_20261014/qa/compatible_composition_weights.csv')
c.to_csv(s/'mixtures.csv',index=False)
print(a.groupby('rt_quality').size())
print(a.groupby('rt_quality').date.nunique())
print('acm',a[['time_error_s','distance_km','height_error_m']].abs().max())
print('bma',u[['time_offset_s','distance_km','sza_difference_deg']].abs().max())