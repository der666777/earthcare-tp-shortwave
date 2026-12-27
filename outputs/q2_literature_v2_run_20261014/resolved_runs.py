"""Resolve original run records and explicitly versioned diagnostic repairs."""
from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def records(mode,base=R):
 for p in sorted((base/mode/'profiles').glob('*.json')):
  d=json.loads(p.read_text())
  if d['status']!='complete':
   q=R/'repairs'/mode/'profiles'/p.name
   if q.exists():
    repaired=json.loads(q.read_text());assert repaired['original_failed_record_sha']==sha(p)
    if repaired['status']=='complete':p,d=q,repaired
  yield p,d
def status(mode,base=R):
 old=json.loads((base/mode/'final_status.json').read_text());items=list(records(mode,base));accepted=sum(d['status']=='complete' for _,d in items)
 result=dict(planned=old['planned'],completed=len(items),accepted=accepted,failed=len(items)-accepted,original_failed=old['failed'],repaired=sum('repairs' in p.parts for p,_ in items),solver_calls=sum(h['checks']['actual_solves'] for _,d in items if d['status']=='complete' for h in d['history']),seconds_original_run=old['seconds'])
 assert result['completed']==result['planned'] and result['failed']==0,result
 (base/mode/'resolved_status.json').write_text(json.dumps(result,indent=2),encoding='utf-8');return result
