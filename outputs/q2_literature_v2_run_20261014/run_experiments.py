"""Frozen queues, independent refinement and adaptive sign brackets."""
from pathlib import Path
import os,sys,json,csv,time,hashlib,argparse,traceback
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import engine as E
R=Path(__file__).resolve().parent
def save(p,x):
 p=Path(p);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def curve_groups(specs):
 out={}
 for x in specs:
  if x['label'].startswith('s') and 'cloud_tau' not in x:out.setdefault((x['absorption'],x['cloud']),[]).append(x)
 return {k:sorted(v,key=lambda x:x['offset']) for k,v in out.items()}
def curve_brackets(coarse,fine,specs):
 out=[]
 for group,items in curve_groups(specs).items():
  valid=[]
  for x in items:
   k=x['label']
   if k not in coarse.results:continue
   sg=E.stable_sign(coarse.results[k]['toa_D'],fine.results[k]['toa_D'])
   if sg:valid.append((x,sg))
  for (a,sa),(b,sb) in zip(valid[:-1],valid[1:]):
   if sa!=sb:out.append(dict(absorption=group[0],cloud=group[1],lower=a['offset'],upper=b['offset'],direction='negative_to_positive' if sa<0 else 'positive_to_negative',left=a['label'],right=b['label']))
 return out
def process(row,mode,design_sha,out):
 out=Path(out);dest=out/'profiles'/(row['profile_id']+'.json')
 if dest.exists():
  prior=json.loads(dest.read_text(encoding='utf-8'));assert prior['design_sha']==design_sha
  if prior['status']=='complete':return prior
  raise ValueError('Unsuccessful existing checkpoint; preserve and diagnose before rerun')
 start=time.monotonic();rec=dict(profile_id=row['profile_id'],date=row['date'],mode=mode,design_sha=design_sha,status='running',history=[])
 try:
  original=E.P.load_column(row['profile_id']);bottom=float(row['target_bottom_m']);top=float(row['target_top_m'])
  active=(original['target_fraction']>0)&(original['aerosol_extinction_per_m']>0)
  source_edges=np.unique(np.r_[original['height_level_m'][:-1][active],original['height_level_m'][1:][active],bottom,top])
  extra=[b+h for h in [-1000,-500,500,1000] for b in source_edges] if mode=='M3' else []
  specs=E.m1_specs() if mode=='M1' else E.m2_specs(row) if mode=='M2' else E.m3_specs()
  if mode=='M2':specs += [E.spec(f'tau{tau:g}_s{s:g}',absorption=s,cloud_tau=tau) for s in [.8,1,1.2] for tau in [0,.1,.3,1,3,10,30]]
  evaluators={};f=max(2,int(float(row['refinement'])));initial_factor=f
  def at(n):
   if n not in evaluators:evaluators[n]=E.Evaluator(E.split(original,bottom,top,n,extra),row)
   ev=evaluators[n]
   for x in specs:ev.evaluate(x)
   return ev
  def converge():
   nonlocal f
   while f<=128:
    a=at(f);b=at(f*2);err=E.compare(a,b)
    if E.accepted(err):return a,b,err
    f*=2
   raise ValueError('Numerical grid convergence failed through 128/256')
  coarse,fine,err=converge();nearzero_extra=False
  if any(abs(v['toa_D'])<.1 for k,v in coarse.results.items() if not k.startswith('zero')) and f<128:
   f*=2;coarse,fine,err=converge();nearzero_extra=True
  adaptive=[]
  if mode=='M2':
   # One midpoint check around initial near-zero/turning segments.
   extra_specs=[]
   for group,items in curve_groups(specs).items():
    for i,(a,b) in enumerate(zip(items[:-1],items[1:])):
     ka,kb=a['label'],b['label']
     if ka not in coarse.results or kb not in coarse.results:continue
     va=coarse.results[ka]['toa_D'];vb=coarse.results[kb]['toa_D'];turn=False
     if i>0:
      vp=coarse.results[items[i-1]['label']]['toa_D'];turn=(va-vp)*(vb-va)<0
     if min(abs(va),abs(vb))<.1 or turn:
      mid=(a['offset']+b['offset'])/2
      extra_specs.append(E.spec(f's{group[0]:g}_c{group[1]:g}_a{mid:+.8f}',absorption=group[0],cloud=group[1],offset=mid))
   specs+=extra_specs;coarse,fine,err=converge()
   for round_ in range(12):
    proposed=[];known={x['label'] for x in specs}
    for br in curve_brackets(coarse,fine,specs):
     if br['upper']-br['lower']<=.005:continue
     mid=(br['lower']+br['upper'])/2;k=f"s{br['absorption']:g}_c{br['cloud']:g}_a{mid:+.8f}"
     if k not in known:proposed.append(E.spec(k,absorption=br['absorption'],cloud=br['cloud'],offset=mid))
     else:
      inner=sorted(x['offset'] for x in specs if x['label'].startswith('s') and x['absorption']==br['absorption'] and x['cloud']==br['cloud'] and br['lower']<x['offset']<br['upper'])
      if inner:
       for left,right in [(br['lower'],inner[0]),(inner[-1],br['upper'])]:
        if right-left<=.005:continue
        edge_mid=(left+right)/2;edge_key=f"s{br['absorption']:g}_c{br['cloud']:g}_a{edge_mid:+.8f}"
        if edge_key not in known:proposed.append(E.spec(edge_key,absorption=br['absorption'],cloud=br['cloud'],offset=edge_mid))
    if not proposed:break
    specs+=proposed;coarse,fine,err=converge();adaptive.append(dict(round=round_+1,added=len(proposed),factor=f))
   rec['root_brackets']=curve_brackets(coarse,fine,specs)
   for br in rec['root_brackets']:br['resolution_status']='width_reached' if br['upper']-br['lower']<=.005 else 'near_zero_or_iteration_limited'
   rec['adaptive_rounds']=adaptive
  # New adaptive points near zero also receive an additional independent grid.
  if not nearzero_extra and any(abs(v['toa_D'])<.1 for k,v in coarse.results.items() if not k.startswith('zero')) and f<128:
   f*=2;coarse,fine,err=converge();nearzero_extra=True
   if mode=='M2':
    rec['root_brackets']=curve_brackets(coarse,fine,specs)
    for br in rec['root_brackets']:br['resolution_status']='width_reached' if br['upper']-br['lower']<=.005 else 'near_zero_or_iteration_limited'
  for factor,ev in sorted(evaluators.items()):rec['history'].append(dict(factor=factor,checks=ev.checks,states=len(ev.results),infeasible=len(ev.invalid)))
  for tag,ev in [('coarse',coarse),('fine',fine)]:
   path=out/'flux_profiles'/(row['profile_id']+'_'+tag+'.npz');ev.save_flux(path)
  old=json.loads((E.PRE/'q2/profiles'/(row['profile_id']+'.json')).read_text(encoding='utf-8'))
  oldbase=old['results']['baseline|1.0_+0.00'];base='L1_s1_c1' if mode=='M1' else 'vbaseline_s1' if mode=='M3' else 's1_c1_a+0.00000000'
  baseerr=max(abs(coarse.results[base][loc+'_D']-oldbase[loc+'_D']) for loc in ['toa','sfc','atm'])
  assert baseerr<=.05,('Original baseline mismatch',baseerr)
  rec.update(status='complete',initial_factor=initial_factor,refinement=f,precision_factor=f*2,near_zero_extra_grid=nearzero_extra,errors=err,baseline_error=baseerr,results=coarse.results,precision_results=fine.results,infeasible=coarse.invalid,planned_states=len(specs))
 except Exception as e:
  rec.update(status='failed',error=repr(e),traceback=traceback.format_exc())
  if 'evaluators' in locals() and not rec['history']:
   for factor,ev in sorted(evaluators.items()):rec['history'].append(dict(factor=factor,checks=ev.checks,states=len(ev.results),infeasible=len(ev.invalid)))
 rec['seconds']=time.monotonic()-start;save(dest,rec);return rec
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['M1','M2','M3'],required=True);ap.add_argument('--pilot',action='store_true');ap.add_argument('--workers',type=int,default=8);args=ap.parse_args()
 design=json.loads((R/'design_frozen.json').read_text(encoding='utf-8'))
 for name,digest in design['code_hashes'].items():assert sha(R/name)==digest,name
 queue='pilot_queue.csv' if args.pilot else 'full_queue.csv' if args.mode=='M1' else 'reference_queue.csv'
 assert sha(R/queue)==design['queue_hashes'][queue]
 with (R/queue).open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
 design_sha=sha(R/'design_frozen.json');out=R/(args.mode+('_pilot' if args.pilot else ''))
 (out/'profiles').mkdir(parents=True,exist_ok=True);(out/'flux_profiles').mkdir(exist_ok=True)
 save(out/'run_manifest.json',dict(mode=args.mode,pilot=args.pilot,queue=queue,columns=len(rows),workers=args.workers,python=sys.executable,design_sha=design_sha,pid=os.getpid(),hard_timeout_seconds=14400))
 done=[];start=time.monotonic()
 with ProcessPoolExecutor(max_workers=args.workers,initializer=E.initialize) as pool:
  futures=[pool.submit(process,row,args.mode,design_sha,str(out)) for row in rows]
  for future in as_completed(futures,timeout=14400):
   result=future.result();done.append(result)
   status=dict(planned=len(rows),completed=len(done),accepted=sum(r['status']=='complete' for r in done),failed=sum(r['status']!='complete' for r in done),seconds=time.monotonic()-start,solver_calls=sum(h['checks']['actual_solves'] for r in done for h in r['history']))
   save(out/'status.json',status)
   if len(done)%25==0 or args.pilot or result['status']!='complete':print(args.mode,len(done),'/',len(rows),'accepted',status['accepted'],'failed',status['failed'],'seconds',round(status['seconds'],1),flush=True)
 save(out/'final_status.json',status);print(json.dumps(status),flush=True)
 if status['failed']:raise SystemExit(2)
if __name__=='__main__':main()
