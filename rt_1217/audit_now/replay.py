from pathlib import Path
import sys,csv,hashlib,time,json,os
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R))
import run_rt as rt
import numpy as np
from concurrent.futures import ProcessPoolExecutor
W=R.parent
def rows(p):
 with open(p,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def repeat(rec):
 r,s,special=rec
 pid=r['profile_id']
 ans={'profile_id':pid}
 try:
  b=rt.E.P.load_column(pid)
  fac=int(r['qa_refinement'])
  def nominal(k):
   net=rt.evaluate(b,r,k,[],[])[1]
   return np.array([net[0],net[-1],net[0]-net[-1],*list(-np.diff(net))])
  a=nominal(fac*2);c=nominal(fac)
  obs=np.array([float(s[k]) for k in ['D_fine','above','within','below']])
  ans.update(factor=fac*2,coarse_err=abs(c[0]-float(s['D'])),fine_err=abs(a[[0,3,4,5]]-obs).max(),sfc_err=abs(a[1]-float(r['sfc_fine'])),grid=abs(a[:3]-c[:3]).max(),toa=a[0],sfc=a[1],atm=a[2],above=a[3],within=a[4],below=a[5])
  seed=int.from_bytes(hashlib.sha256(pid.encode()).digest()[:4],'little')
  with np.load(rt.ARCHIVE/'mc_profiles'/(pid+'.npz')) as arc:
   draws=arc['draws'];fac2=int(arc['factor']);shifts=arc['ssa_logit_shifts'];eff=arc['effects'];ssa=float(arc['visible_ssa_baseline'])
  rng=np.random.default_rng(int.from_bytes(hashlib.sha256(('20261114:'+pid).encode()).digest()[:8],'little'))
  def ln(cf,n):
   sig=np.sqrt(np.log1p(cf**2));return rng.lognormal(-sig**2/2,sig,n)
  albs=[float(b[k]) for k in rt.E.P.ALBEDOS]
  def gen(n):
   t=ln(.3,n);u=ln(.2,n);return np.column_stack([t,rt.draw(rng,n,-ssa,1-ssa,.03),u,rt.draw(rng,n,-min(albs),1-max(albs),.02)])
  ans.update(rng200=abs(gen(200)-draws).max(),draw_index=seed%200)
  if (R/'ssa'/(pid+'.npz')).exists():
   with np.load(R/'ssa'/(pid+'.npz')) as arc:
    goal=np.minimum(1.,ssa+np.array([-.02,0,.02]));m,val=rt.shifts(b,r,goal)
    d=np.column_stack([np.ones(3),goal-ssa,np.ones(3),np.zeros(3)])
    a0=rt.evaluate(b,r,int(arc['fac']),d,m)[0]
    c0=rt.evaluate(b,r,int(arc['fac'])//2,d,m)[0]
    ans.update(ssa_err=abs(rt.delta(a0)-arc['delta']).max(),ssa_coarse_err=abs(rt.delta(c0)-arc['coarse']).max(),ssa_target_err=abs(goal-val).max())
   with np.load(R/'mc'/(pid+'.npz')) as z:
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(('20261217:extension:'+pid).encode()).digest()[:8],'little'))
    new=np.vstack([draws,gen(800)])
    ii=np.arange(1000) if True else np.array([seed%200,200+seed%299,500+seed%499,999])
    m,val=rt.shifts(b,r,ssa+new[ii,1])
    m[ii<200]=shifts[ii[ii<200]]
    a0=rt.evaluate(b,r,int(z['fac']),new[ii],m)[0]
    ans.update(rng1000=abs(new-z['draws']).max(),mc_n=len(ii),mc_err=abs(rt.delta(a0)-z['delta'][ii]).max(),mc_first=abs(rt.ends(a0)[0]-eff[ii[0]]).max())
  else:
   j=seed%200
   test=rt.evaluate(b,r,fac2,draws[j:j+1],shifts[j:j+1])[0]
   ans.update(mc_n=1,mc_first=abs(rt.ends(test)[0]-eff[j]).max())
 except Exception as e:ans['error']=repr(e)[:250]
 return ans
if __name__=='__main__':
 x=rows(W/'outputs/amt_expanded_integrated_20261102/source/analysis_master.csv')
 y={r['profile_id']:r for r in rows(W/'tmp/dec16_ar/data/selection.csv')}
 a=rows(W/'tmp/dec16_ar/results/summary.csv')
 group={k:sorted([r['profile_id'] for r in a if int(r['binc'])==k],key=lambda pid:hashlib.sha256(pid.encode()).digest()) for k in [-10,-5,0,5]}
 spec=set(sum([v[:2] for v in group.values()],[]))|{r['profile_id'] for r in a if int(r['binc'])==0 and float(r['target_ssa_visible'])>.98}
 tasks=[(r,y[r['profile_id']],r['profile_id'] in spec) for r in x]
 if 'test' in sys.argv:
  rt.E.initialize()
  for t in tasks[:3]+[t for t in tasks if (R/'ssa'/(t[0]['profile_id']+'.npz')).exists()][:1]:print(repeat((t[0],t[1],False)))
 else:
  tasks.sort(key=lambda t:((R/'ssa'/(t[0]['profile_id']+'.npz')).exists(),t[0]['profile_id'] not in group[0]))
  t0=time.time()
  with ProcessPoolExecutor(max_workers=16,initializer=rt.E.initialize) as pool,open(R/'audit_now/replayed.jsonl','w') as f:
   from concurrent.futures import as_completed
   jobs=[pool.submit(repeat,t) for t in tasks]
   for i,h in enumerate(as_completed(jobs)):
    ans=h.result();print(json.dumps(ans),file=f,flush=True)
    if (i+1)%100==0:print(i+1,round(time.time()-t0),flush=True)


