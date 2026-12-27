"""Verify immutable input/model lineage and freeze execution queues before runs."""
from pathlib import Path
import json,hashlib,datetime,shutil
import pandas as pd
R=Path(__file__).resolve().parent
P=R.parent/'q1_q2_q5_optimized_20261013'
L=R.parent/'researchwrite/q2_sign_literature_20261014'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def main():
 assert not (R/'design_frozen.json').exists(),'Existing design must not be silently overwritten'
 old=json.loads((P/'design_frozen.json').read_text(encoding='utf-8'))
 checked=[]
 for item in old['model_hashes_verified']:
  actual=sha(item['path']);assert actual==item['sha256'],item['path'];checked.append(item)
 for name,digest in old['current_solver_code_sha256'].items():
  assert sha(P/name)==digest,name
 registry=pd.read_csv(P/'source_inputs/fresh_npz_hashes.csv')
 for row in registry.itertuples():
  assert sha(row.path)==row.sha256,row.path
 full=pd.read_csv(R.parent/'q2_net_sign_drivers_20261014/full_source_cohort.csv')
 geo=pd.read_csv(L/'sources/geometry_support.csv').drop(columns='date')
 full=full.merge(geo,on='profile_id',validate='one_to_one');assert len(full)==5504
 full.to_csv(R/'full_queue.csv',index=False)
 for name in ['pilot','reference']:
  shutil.copyfile(L/f'sources/{name}_queue_proposed.csv',R/f'{name}_queue.csv')
 shutil.copyfile(L/'experiment_config_v2.json',R/'execution_config.json')
 files=['engine.py','run_experiments.py','prepare_run.py','qa/compatible_composition_scenarios.npz','qa/compatible_composition_scenarios.json']
 design=dict(version='q2_literature_v2_execution_20261014',created=datetime.datetime.now().astimezone().isoformat(),
  config=json.loads((R/'execution_config.json').read_text(encoding='utf-8')),source_npz_verified=len(registry),model_files_verified=len(checked),
  source_registry_sha256=sha(P/'source_inputs/fresh_npz_hashes.csv'),old_design_sha256=sha(P/'design_frozen.json'),
  literature_plan_sha256=sha(L/'Q2实验方案_文献优化版.md'),code_hashes={n:sha(R/n) for n in files},
  queue_hashes={f'{n}_queue.csv':sha(R/f'{n}_queue.csv') for n in ['full','pilot','reference']},
  operational_clarifications=['M1 includes independently solved zero-target controls in both skies.',
   'M3 compatible composition q=0.8/1.2 is a separate fixed-load block with covarying extinction ratio, SSA and g; it is not crossed with arbitrary absorption changes.',
   'All 14-band target optical moments and complete broadband flux profiles are retained.',
   'M2 retains finite-domain, multiple-root and unresolved near-zero brackets; no claim of exhaustive continuous root detection.',
   'M5 external validation is gated by actual co-located data availability; local data audit does not constitute independent validation.'])
 save(R/'design_frozen.json',design)
 save(R/'qa/input_integrity.json',dict(status='PASS',source_npz=len(registry),model_files=len(checked),solver_files=len(old['current_solver_code_sha256']),full_columns=len(full),dates=full.date.nunique()))
 print(json.dumps(dict(status='PASS',source_npz=len(registry),model_files=len(checked),columns=len(full),design_sha=sha(R/'design_frozen.json'))))
if __name__=='__main__':main()
