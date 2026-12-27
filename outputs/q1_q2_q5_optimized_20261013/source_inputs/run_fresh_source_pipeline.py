from pathlib import Path
import subprocess,sys,json,time
HERE=Path(__file__).resolve().parent
STEPS=['build_fresh_registry.py','screen_annual_native_tracks.py','extract_annual_ebd_targets.py','audit_annual_input_lineage.py','validate_solar_geometry.py','prepare_annual_columns.py','prepare_rain_inputs_v2.py','finalize_fresh_source_inputs.py']
def main():
 start=time.monotonic()
 begin=STEPS.index(sys.argv[2]) if len(sys.argv)>2 and sys.argv[1]=='--start-at' else 0
 for script in STEPS[begin:]:
  status=dict(stage=script,status='RUNNING_FROM_NATIVE_H5',elapsed_seconds=time.monotonic()-start);(HERE/'pipeline_status.json').write_text(json.dumps(status,indent=2),encoding='utf-8');print('source stage',script,flush=True)
  with (HERE/'source_pipeline.log').open('a',encoding='utf-8') as log:
   log.write('source stage '+script+'\n');log.flush()
   result=subprocess.run([sys.executable,str(HERE/script)],cwd=HERE,stdout=log,stderr=subprocess.STDOUT)
  if result.returncode:
   status.update(status='FAILED',exit_code=result.returncode);(HERE/'pipeline_status.json').write_text(json.dumps(status,indent=2),encoding='utf-8');raise SystemExit(result.returncode)
 (HERE/'pipeline_status.json').write_text(json.dumps(dict(status='FRESH_INPUTS_COMPLETE',elapsed_seconds=time.monotonic()-start),indent=2),encoding='utf-8')
if __name__=='__main__':main()
