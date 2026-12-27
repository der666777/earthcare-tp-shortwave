"""Native RRTMG-SW paired input-uncertainty ensemble; no response surrogate."""
from pathlib import Path
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,csv,json,time,hashlib,traceback,argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
R=Path(__file__).resolve().parent; W=R.parent
sys.path.insert(0,str(W/'q2_literature_v2_run_20261014'));import engine as E

class Prepared:
 def __init__(self,c,cloud):
  self.c=c;rt=E.P.solve.__globals__['rrtmg_sw'];self.rt=rt;n=len(c['pressure_layer_pa']);b=int(rt.parrrsw.nbndsw);k=int(rt.parrrsw.ngptsw)
  self.n=n;self.b=b
  F=lambda a:np.asfortranarray(a,dtype=float)
  rev=lambda key:F(c[key][::-1][None,:])
  self.p=rev('pressure_layer_pa')/100;self.pl=rev('pressure_level_pa')/100
  self.t=rev('temperature_layer_k');self.tl=rev('temperature_level_k');q=rev('specific_humidity');self.h2o=F(q/(1-q)*28.97/18.01528)
  self.gas=[rev(x) for x in ['o3_vmr','co2_vmr','ch4_vmr','n2o_vmr','o2_vmr']]
  self.st=np.array([float(c['surface_temperature_k'])]);self.cos=np.array([np.cos(np.deg2rad(float(c['solar_zenith_deg'])))]);self.albs=[float(c[x]) for x in E.P.ALBEDOS]
  self.z3=np.zeros((k,1,n),order='F');self.z2=np.zeros((1,n),order='F');self.ecaer=np.zeros((1,n,int(rt.parrrsw.naerec)),order='F')
  self.cldf=self.z3.copy(order='F');self.ctau=self.z3.copy(order='F');self.cw=self.z3.copy(order='F');self.cg=self.z3.copy(order='F');self.cf=self.z3.copy(order='F')
  for band in range(b):
   lo=0 if band==0 else int(getattr(rt.parrrsw,f'ngs{band+15}'));hi=int(getattr(rt.parrrsw,f'ngs{band+16}'))
   for dst,src in zip([self.ctau,self.cw,self.cg,self.cf],cloud):dst[lo:hi,0,:]=src[::-1,band]
  self.cldf[:]=np.any(cloud[0]>0,axis=1)[::-1][None,None,:]
  self.onesb=np.ones(b);self.ones2=np.ones(2);self.one=np.array([1.]);self.scalar=np.array(1.)
 def solve(self,aero,cloud_factor=1.,offset=0.):
  t,w,g=[np.asfortranarray(x[::-1][None,:,:]) for x in aero]
  alb=[np.array([a+offset]) for a in self.albs]
  up,down,*_=self.rt.climlab_rrtmg_sw(1,self.n,1,10,self.p,self.pl,self.t,self.tl,self.st,self.h2o,*self.gas,*alb,self.cos,self.one,0,float(self.c['irradiance_solar_wm2']),-1,0,1,1,self.cldf,self.ctau*cloud_factor,self.cw,self.cg,self.cf,self.z3,self.z3,self.z2,self.z2,t,w,g,self.ecaer,self.onesb,self.ones2,self.scalar)
  net=down[0,::-1]-up[0,::-1]
  assert np.isfinite(net).all()
  return np.array([net[0],net[-1],net[0]-net[-1]])

def draw(rng,n,lo,hi,std):
 out=[]
 while len(out)<n:
  v=rng.normal(0,std,max(n,32));out.extend(v[(v>=lo)&(v<=hi)].tolist())
 return np.asarray(out[:n])

def process(row,n=200):
 pid=row['profile_id'];dest=R/'mc_profiles'/f'{pid}.npz'
 if dest.exists():
  prior=np.load(dest)
  if prior['effects'].shape!=(n,3):raise ValueError('Checkpoint draw count differs')
  return dict(profile_id=pid,status='complete',cached=True)
 begin=time.monotonic()
 try:
  base=E.P.load_column(pid)
  archive=W/'q2_literature_v2_run_20261014/M1/profiles'/f'{pid}.json'
  rec=json.loads(archive.read_text(encoding='utf-8'))
  if rec['status']!='complete':rec=json.loads((W/'q2_literature_v2_run_20261014/repairs/M1/profiles'/f'{pid}.json').read_text(encoding='utf-8'))
  factor=int(rec['precision_factor'])
  c=E.split(base,float(row['target_bottom_m']),float(row['target_top_m']),1)
  ev=E.Evaluator(c,row);bm,tm,cloud=ev.build('baseline');t,s,sg=tm;wt=E.divide(s,t);gt=E.divide(sg,s);active=t>0
  prep=Prepared(c,cloud);bg=E.optics(bm)
  baseline=prep.solve(E.optics(tuple(a+b for a,b in zip(bm,tm))))-prep.solve(bg)
  reference=np.array([float(row['toa_fine']),float(row['sfc_fine']),float(row['atm_fine'])])
  seed=int.from_bytes(hashlib.sha256(('20261114:'+pid).encode()).digest()[:8],'little');rng=np.random.default_rng(seed)
  sig=np.sqrt(np.log1p(.3**2));load=rng.lognormal(-sig**2/2,sig,n)
  sig=np.sqrt(np.log1p(.2**2));cf=rng.lognormal(-sig**2/2,sig,n)
  vis0=float(np.sum(s[:,9])/np.sum(t[:,9]));dw=draw(rng,n,-vis0,1-vis0,.03);visdraw=vis0+dw
  # Solve a common log-odds shift so the layer-integrated visible SSA equals each draw.
  vv=wt[:,9];weights=t[:,9];use=weights>0;vv=vv[use];weights=weights[use];weights=weights/weights.sum()
  logit=np.log(vv/(1-vv));left=np.full(n,-50.);right=np.full(n,50.)
  for step in range(50):
   mid=(left+right)/2;aggregate=np.sum(weights[None,:]/(1+np.exp(-logit[None,:]-mid[:,None])),axis=1);low=aggregate<visdraw;left=np.where(low,mid,left);right=np.where(low,right,mid)
  shifts=(left+right)/2
  da=draw(rng,n,-min(prep.albs),1-max(prep.albs),.02)
  def run(fac):
   cc=E.split(base,float(row['target_bottom_m']),float(row['target_top_m']),fac)
   ee=E.Evaluator(cc,row);bb,ttt,cl=ee.build('baseline');tt0,ss0,sg0=ttt;ww=E.divide(ss0,tt0);gg=E.divide(sg0,ss0);ac=tt0>0
   pp=Prepared(cc,cl);bg0=E.optics(bb);bl=pp.solve(E.optics(tuple(a+b for a,b in zip(bb,ttt))))-pp.solve(bg0)
   out=np.empty((n,3))
   for i in range(n):
    # Odds transform preserves physical bounds at every band without forcing equal absolute shifts.
    mult=np.exp(shifts[i]);changed=np.divide(mult*ww,1-ww+mult*ww,out=np.zeros_like(ww),where=ac)
    achieved=np.sum(tt0[:,9]*changed[:,9])/np.sum(tt0[:,9]);assert abs(achieved-visdraw[i])<1e-10
    ta=tt0*load[i];sc=ta*changed;mom=(ta,sc,sc*gg)
    ao=E.optics(tuple(a+b for a,b in zip(bb,mom)))
    out[i]=pp.solve(ao,cf[i],da[i])-pp.solve(bg0,cf[i],da[i])
   return out,bl,len(cc['height_layer_m'])
  history=[];prev,bl0,nlay=run(1);fac=2
  while True:
   effects,baseline,nlay=run(fac);err=float(np.max(abs(effects-prev)));berr=float(np.max(abs(baseline-reference)))
   history.append(dict(factor=fac,effect_grid_error=err,baseline_reference_error=berr))
   if err<=.05 and berr<=.05:break
   if fac>=max(32,factor):raise ValueError(('MC paired-effect convergence failed',history))
   prev=effects;fac*=2
  maxclosure=float(np.max(abs(effects[:,0]-effects[:,1]-effects[:,2])))
  assert maxclosure<1e-8
  np.savez_compressed(dest,effects=effects,draws=np.c_[load,dw,cf,da],ssa_logit_shifts=shifts,visible_ssa_baseline=vis0,baseline=baseline,seed=np.array(seed,dtype=np.uint64),factor=fac,nlay=nlay,seconds=time.monotonic()-begin,maxclosure=maxclosure,history=json.dumps(history),reference_factor=factor)
  return dict(profile_id=pid,status='complete',seconds=time.monotonic()-begin,nlay=nlay,factor=fac)
 except Exception as e:
  error=dict(profile_id=pid,status='failed',error=repr(e),traceback=traceback.format_exc());(R/'mc_errors'/f'{pid}.json').write_text(json.dumps(error,indent=2),encoding='utf-8');return error

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--limit',type=int,default=0);ap.add_argument('--workers',type=int,default=8);ap.add_argument('--draws',type=int,default=200);args=ap.parse_args()
 for sub in ['mc_profiles','mc_errors']:(R/sub).mkdir(exist_ok=True)
 rows=list(csv.DictReader(open(W/'amt_expanded_integrated_20261102/source/analysis_master.csv',encoding='utf-8-sig')))
 if args.limit:rows=rows[:args.limit]
 manifest=dict(columns=len(rows),draws=args.draws,workers=args.workers,seed_rule='sha256(20261114:profile_id), first 64 bits little endian',extinction='target lognormal multiplier, mean1 CV0.30',ssa='layer-integrated visible SSA truncated N(baseline,.03^2) on[0,1]; exact common log-odds shift maps all spectral/layer SSA to match each visible draw',cloud='all hydrometeor tau multiplier lognormal mean1 CV0.20',albedo='common additive truncated N(0,.02^2), permissible intersection of four channels',correlation='four parameters mutually independent; within-column spectral/vertical perturbation coherent; on/off use identical background draw',numerics='all 200 paired effects, all3 endpoints converge across two grids within .05 Wm-2; nominal endpoints agree with archived fine grid within .05',interpretation='conditional sensitivity ensemble, not calibrated physical error confidence',code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),python=sys.executable)
 (R/'mc_final_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
 start=time.monotonic();done=[]
 with ProcessPoolExecutor(max_workers=args.workers,initializer=E.initialize) as pool:
  fs={pool.submit(process,row,args.draws):row['profile_id'] for row in rows}
  for f in as_completed(fs):
   result=f.result();done.append(result)
   status=dict(planned=len(rows),completed=len(done),accepted=sum(x['status']=='complete' for x in done),failed=sum(x['status']!='complete' for x in done),elapsed_seconds=time.monotonic()-start)
   (R/'mc_final_status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
   if len(done)%20==0 or result['status']!='complete':print(json.dumps({**status,'last':result}),flush=True)
 (R/'mc_final_completion.json').write_text(json.dumps(done,indent=2),encoding='utf-8')
 print(json.dumps(status),flush=True)
if __name__=='__main__':main()
