from pathlib import Path
import sys,os,time,csv,hashlib,json,traceback
from concurrent.futures import ProcessPoolExecutor,as_completed
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
W=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(W/'tmp'))
from dec10_layer_mc import E,Prepared,ARCHIVE,evaluate
from mc_final_run import draw
import numpy as np
R=Path(__file__).resolve().parent
D=W/'tmp/dec16_ar'
def read(f):return list(csv.DictReader(f.open(encoding='utf-8-sig')))
def inputs():
 x=read(D/'results/summary.csv')
 y={r['profile_id']:r for r in read(W/'outputs/amt_expanded_integrated_20261102/source/analysis_master.csv')}
 a=[(v,y[v['profile_id']]) for v in x if int(v['binc']) in [-10,-5,0,5]]
 assert len(a)==279 and sum(int(v['binc'])==0 for v,r in a)==82
 for v,r in a:assert -.05-1e-9<=float(v['D_fine'])-.1*int(v['binc'])<.05
 return a
def shifts(base,r,goals):
 c=E.split(base,float(r['target_bottom_m']),float(r['target_top_m']),1)
 _,(t,s,_),cl=E.Evaluator(c,r).build('baseline')
 a=t[:,9]>0
 w=s[a,9]/t[a,9];wt=t[a,9]/t[a,9].sum()
 assert abs(np.dot(w,wt)-float(r['target_ssa_visible']))<1e-9
 ll=np.log(w/(1-w))
 lo=np.full(len(goals),-50.);hi=-lo
 for step in range(51):
  m=(lo+hi)/2
  val=np.sum(wt/(1+np.exp(-ll-m[:,None])),1)
  lo=np.where(val<goals,m,lo);hi=np.where(val<goals,hi,m)
 assert abs(val-goals).max()<1e-11
 return m,val
def delta(a):return np.column_stack((a[:,0],-np.diff(a,axis=1)))
def ends(a):return np.column_stack((a[:,0],a[:,-1],a[:,0]-a[:,-1]))
def job(arg):
 v,r,mode=arg
 pid=v['profile_id']
 dest=R/mode/(pid+'.npz')
 if dest.exists():return 'cached'
 t0=time.monotonic()
 b=E.P.load_column(pid)
 with np.load(ARCHIVE/'mc_profiles'/(pid+'.npz')) as arc:
  fac=int(arc['factor']);d0=arc['draws'];m0=arc['ssa_logit_shifts'];ssa=float(arc['visible_ssa_baseline']);ref=arc['baseline'];eff=arc['effects']
 assert abs(ssa-float(v['target_ssa_visible']))<1e-9
 fine=int(v['base_factor'])
 if mode=='ssa':
  goals=np.minimum(1.,ssa+np.array([-.02,0,.02]))
  m,actual=shifts(b,r,goals)
  draws=np.column_stack([np.ones(3),goals-ssa,np.ones(3),np.zeros(3)])
  a,n=evaluate(b,r,fine,draws,m)
  c,cn=evaluate(b,r,fine//2,draws,m)
  err=max(abs(delta(a)[1]-np.array([float(v[k]) for k in ['D_fine','above','within','below']])).max(),abs(c[1,0]-float(v['D'])))
  assert err<1e-7,(pid,err,fine)
  grid=abs(ends(a)-ends(c)).max()
  h=fine
  while grid>.05:
   h*=2
   assert h<=64
   c=a;a,_=evaluate(b,r,h,draws,m)
   grid=abs(ends(a)-ends(c)).max()
  np.savez_compressed(dest,goals=goals,achieved=actual,delta=delta(a),coarse=delta(c),grid=grid,fac=h,err=err,shifts=m)
 else:
  seed=int.from_bytes(hashlib.sha256(('20261217:extension:'+pid).encode()).digest()[:8],'little')
  rng=np.random.default_rng(seed)
  def logn(cv):
   sig=np.sqrt(np.log1p(cv**2));return rng.lognormal(-sig**2/2,sig,800)
  load=logn(.3);cf=logn(.2);dw=draw(rng,800,-ssa,1-ssa,.03)
  alb=[float(b[k]) for k in E.P.ALBEDOS]
  da=draw(rng,800,-min(alb),1-max(alb),.02)
  draws=np.vstack([d0,np.column_stack([load,dw,cf,da])])
  m,actual=shifts(b,r,ssa+draws[:,1])
  assert abs(m[:200]-m0).max()<1e-7
  m[:200]=m0
  with np.load(W/'outputs/comment_revision_20261210/diagnostics/layer_ensemble'/(pid+'.npz')) as old:
   layers=old['layers']
  # Preserve the archived 200 draws and compare their replay on the archived converged grid.
  a,n=evaluate(b,r,fac,draws,m)
  err=max(abs(ends(a[:200])-eff).max(),abs(delta(a[:200])[:,1:]-layers).max(),abs(n[[0,3]]-ref[:2]).max())
  assert err<1e-7,(pid,err)
  c,_=evaluate(b,r,fac//2,draws,m)
  grid=abs(ends(a)-ends(c)).max();h=fac
  while grid>.05:
   h*=2
   assert h<=64
   c=a;a,n=evaluate(b,r,h,draws,m)
   grid=abs(ends(a)-ends(c)).max()
  np.savez_compressed(dest,delta=delta(a),draws=draws,seed=np.uint64(seed),grid=grid,fac=h,orig=fac,err=err,baseline=n,changes=abs(delta(a[:200])[:,1:]-layers).max(),seconds=time.monotonic()-t0)
 return (pid,mode,round(time.monotonic()-t0,2),float(grid),float(err),h)
if __name__=='__main__':
 for m in ['ssa','mc']:(R/m).mkdir(exist_ok=True)
 a=inputs()
 if 'test' in sys.argv:
  E.initialize()
  v,r=next((v,r) for v,r in a if int(v['binc'])==0 and float(v['target_ssa_visible'])>.98)
  for k in ['ssa','mc']:print(job((v,r,k)),flush=True)
 else:
  jobs=[(v,r,k) for k in ['ssa','mc'] for v,r in sorted(a,key=lambda x:(int(x[0]['binc'])!=0,-int(x[0]['base_factor']))) if not (R/k/(v['profile_id']+'.npz')).exists()]
  t=time.monotonic()
  with ProcessPoolExecutor(16,initializer=E.initialize) as pool:
   fs={pool.submit(job,j):j[0]['profile_id'] for j in jobs}
   for i,f in enumerate(as_completed(fs),1):
    try:res=f.result()
    except Exception:
     print('ERROR',fs[f],traceback.format_exc(),flush=True);continue
    if i%20==0 or i==len(fs): print(i,len(fs),time.monotonic()-t,res,flush=True)
