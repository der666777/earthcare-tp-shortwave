"""Moment-conservative prescribed shortwave experiments, native RRTMG."""
from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import sys,json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent
PRE=ROOT.parent/'q1_q2_q5_optimized_20261013'
sys.path.insert(0,str(PRE))
import fresh_physics as P
TOL=dict(rtol=1e-8,atol=1e-10)
ALT=None
def initialize():
 global ALT
 P.initialize();ALT=dict(np.load(ROOT/'qa/compatible_composition_scenarios.npz'))
 for kind,(ratio,w,g) in P.OPTICS.aerosol.items():
  for name,expected in [('ext_ratio',ratio),('ssa',w),('g',g)]:
   assert np.allclose(ALT[f'q1.0_nrl2_type{kind}_{name}'],expected,rtol=1e-12,atol=1e-12)
def divide(a,b):return np.divide(a,b,out=np.zeros_like(a),where=b>0)
def moments(opt):
 t,w,g=opt;return t,t*w,t*w*g
def optics(m):
 t,s,g=m
 assert np.all(t>=0) and np.all(s>=0) and np.all(s<=t+1e-12)
 w=divide(s,t);gg=divide(g,s)
 assert np.all((w>=0)&(w<=1+1e-12)) and np.all(abs(gg)<=1+1e-12)
 # Only floating-point overshoot, not physical state clipping.
 w[np.abs(w-1)<1e-14]=1;gg[np.abs(gg-1)<1e-14]=1
 return t,w,gg
def near(a,b):
 if not np.allclose(a,b,**TOL):raise ValueError('Optical moment conservation failed')
 return float(np.max(abs(a-b)))
def split(col,bottom,top,factor,extra=()):
 """Conservative common grid, including target/diagnostic interfaces."""
 z=np.asarray(col['height_level_m']);n=len(z)-1
 out={k:np.asarray(v).copy() for k,v in col.items() if np.asarray(v).ndim==0}
 indices=[];levels=[float(z[0])];fractions=[];bounds=[bottom,top,*extra]
 for j in range(n):
  cuts=np.unique(np.r_[np.linspace(z[j],z[j+1],factor+1),[b for b in bounds if z[j+1]<b<z[j]]])[::-1]
  for a,b in zip(cuts[:-1],cuts[1:]):
   indices.append(j);levels.append(float(b));fractions.append(((z[j]-a)/(z[j]-z[j+1]),(z[j]-b)/(z[j]-z[j+1])))
 index=np.asarray(indices);ff=np.asarray(fractions);za=np.asarray(levels)
 for k,v in col.items():
  a=np.asarray(v)
  if a.shape==(n,):out[k]=a[index].copy()
 logp=np.log(col['pressure_level_pa']);dp=logp[index+1]-logp[index]
 pt=np.exp(logp[index]+ff[:,0]*dp);pb=np.exp(logp[index]+ff[:,1]*dp)
 out['pressure_level_pa']=np.r_[pt,pb[-1]];out['pressure_layer_pa']=(pb-pt)/np.log(pb/pt)
 temp=col['temperature_level_k'];dt=temp[index+1]-temp[index]
 tt=temp[index]+ff[:,0]*dt;tb=temp[index]+ff[:,1]*dt
 out['temperature_level_k']=np.r_[tt,tb[-1]];out['height_level_m']=za;out['height_layer_m']=(za[:-1]+za[1:])/2
 dz=-np.diff(za);overlap=np.maximum(0,np.minimum(za[:-1],top)-np.maximum(za[1:],bottom));overlap[col['target_fraction'][index]<=0]=0
 out['target_fraction']=overlap/dz;out['target_overlap_m']=overlap
 for k in ['aerosol_extinction_per_m','liquid_water_content_kgm3','ice_water_content_kgm3','rain_water_content_kgm3']:
  near(np.sum(out[k]*dz),np.sum(col[k]*-np.diff(z)))
 return out
def shift_moments(z,m,shift):
 """Translate nonzero layer optical integrals with exact overlap lengths."""
 active=np.any(m[0]>0,axis=1);idx=np.flatnonzero(active)
 if not len(idx) or shift==0:return tuple(x.copy() for x in m)
 top=z[idx]+shift;bottom=z[idx+1]+shift
 if top.max()>z[0]+1e-8 or bottom.min()<z[-1]-1e-8:raise ValueError('infeasible_height')
 overlap=np.maximum(0,np.minimum(z[:-1,None],top[None,:])-np.maximum(z[1:,None],bottom[None,:]))
 weights=overlap/(top-bottom)[None,:]
 moved=tuple(weights@a[idx] for a in m)
 for a,b in zip(m,moved):near(a.sum(axis=0),b.sum(axis=0))
 return moved
def spec(label,**kw):
 x=dict(label=label,load=1.,absorption=1.,cloud=1.,offset=0.,dg=0.,height=0.,sza=None,variant='baseline',pure=False,target_optics='native');x.update(kw);return x
def sid(x):return x['label']
def m1_specs():
 out=[]
 for l in [.5,1.,2.]:
  for s in [.8,1.,1.2]:
   for c in [0.,1.]:out.append(spec(f'L{l:g}_s{s:g}_c{c:g}',load=l,absorption=s,cloud=c))
 for c in [0.,1.]:
  out.append(spec(f'pure_c{c:g}',pure=True,cloud=c))
  out.append(spec(f'zero_c{c:g}',load=0.,cloud=c))
 return out
def m2_specs(row):
 albs=[float(row[k]) for k in P.ALBEDOS];lo=max(-.15,-min(albs));hi=min(.15,1-max(albs))
 offsets=np.unique(np.r_[np.linspace(lo,0,5),np.linspace(0,hi,5)])
 return [spec(f's{s:g}_c{c:g}_a{a:+.8f}',absorption=s,cloud=c,offset=float(a)) for s in [.8,1.,1.2] for c in [.5,1.,2.] for a in offsets]
def m3_specs():
 out=[]
 for s in [.8,1.,1.2]:
  for g in [-.05,0.,.05]:out.append(spec(f'g{g:+.2f}_s{s:g}',absorption=s,dg=g))
  for theta in [30.,45.,60.,75.]:out.append(spec(f'zen{theta:g}_s{s:g}',absorption=s,sza=theta))
  for h in [-1000.,-500.,0.,500.,1000.]:out.append(spec(f'h{h:+g}_s{s:g}',absorption=s,height=h))
  for v in P.VARIANTS:out.append(spec(f'v{v}_s{s:g}',absorption=s,variant=v))
 for q in [.8,1.2]:out.append(spec(f'composition{q:g}',target_optics=f'q{q:g}'))
 return out
def validate(r):
 assert np.isfinite(r['down']).all() and np.isfinite(r['up']).all() and np.isfinite(r['heating_k_day']).all()
 assert r['heating_interior_closure_k_day']<1e-7
 assert -1e-5<=r['up'][0]<=r['down'][0]+1e-5
 net=r['down']-r['up'];return dict(toa=float(net[0]),sfc=float(net[-1]),atm=float(net[0]-net[-1]))
class Evaluator:
 def __init__(self,col,row):
  self.col=col;self.row=row;self.cache={};self.frames={};self.results={};self.invalid={};self.components={}
  self.checks=dict(actual_solves=0,moment_max_error=0.,reconstruction_max_error=0.,zero_target_max_error=0.,interface_error_m=0.)
 def build(self,variant):
  if variant in self.components:return self.components[variant]
  setting=P.VARIANTS[variant];full=P.OPTICS.aerosols(self.col,setting['sulfate_index'],True);bg=P.OPTICS.aerosols(self.col,setting['sulfate_index'],False)
  fm=moments(full);bm=moments(bg);tm=tuple(a-b for a,b in zip(fm,bm))
  for a in tm:
   if np.any(a < -1e-12):raise ValueError('Negative extracted optical moment')
   a[a<0]=0
  for a,b,t in zip(fm,bm,tm):self.checks['reconstruction_max_error']=max(self.checks['reconstruction_max_error'],near(a,b+t))
  cloud=P.OPTICS.clouds(self.col,self.col['rain_effective_radius_m'],**{k:v for k,v in setting.items() if k!='sulfate_index'})
  self.components[variant]=(bm,tm,cloud);return bm,tm,cloud
 def runflux(self,key,inp,aero,cloud):
  if key not in self.cache:
   r=P.solve(inp,aero,clouds=True,cloud_optics=cloud);metrics=validate(r);index=len(self.frames)
   frame=f'r{index:04d}';self.frames[frame]=r
   self.cache[key]=(metrics,frame);self.checks['actual_solves']+=1
  return self.cache[key]
 def evaluate(self,x):
  k=sid(x)
  if k in self.results:return self.results[k]
  bm,tm,cloud=self.build(x['variant']);t,s,sg=(a.copy() for a in tm)
  if x['target_optics']!='native':
   cls=np.asarray(self.col['aerosol_classification']).astype(int)
   tau355=self.col['aerosol_extinction_per_m']*(-np.diff(self.col['height_level_m']))*self.col['target_fraction']
   t=np.zeros_like(t);s=t.copy();sg=t.copy()
   for code in np.unique(cls[tau355>0]):
    kind=code-9 if code>=10 else code
    if kind not in range(1,7):raise ValueError('Unsupported target class for HETEAC composition scenario')
    use=(cls==code)&(tau355>0);prefix=f"{x['target_optics']}_nrl2_type{kind}_"
    ratio=ALT[prefix+'ext_ratio'];ww=ALT[prefix+'ssa'];gg=ALT[prefix+'g']
    t[use]=tau355[use,None]*ratio;s[use]=t[use]*ww;sg[use]=s[use]*gg
  w=divide(s,t);g=divide(sg,s);active=t>0
  wt=np.ones_like(w) if x['pure'] else 1-x['absorption']*(1-w)
  gt=g+x['dg']
  if np.any((wt[active]<0)|(wt[active]>1)) or np.any(abs(gt[active])>1):
   self.invalid[k]='infeasible_optics';return None
  if float(self.row['target_bottom_m'])+x['height']<self.col['height_level_m'][-1] or float(self.row['target_top_m'])+x['height']>self.col['height_level_m'][0]:
   self.invalid[k]='infeasible_height';return None
  t=t*x['load'];s=t*wt;sg=s*gt
  try:changed=shift_moments(self.col['height_level_m'],(t,s,sg),x['height'])
  except ValueError as e:
   if str(e)=='infeasible_height':self.invalid[k]=str(e);return None
   raise
  expected=(t,s,sg)
  for a,b in zip(expected,changed):self.checks['moment_max_error']=max(self.checks['moment_max_error'],near(a.sum(axis=0),b.sum(axis=0)))
  combined=tuple(a+b for a,b in zip(bm,changed));aero=optics(combined)
  for a,b in zip(moments(aero),combined):near(a,b)
  inp={k:np.asarray(v).copy() for k,v in self.col.items()}
  for name in P.ALBEDOS:
   val=float(inp[name])+x['offset']
   if not 0<=val<=1:self.invalid[k]='infeasible_albedo';return None
   inp[name]=np.asarray(val)
  if x['sza'] is not None:inp['solar_zenith_deg']=np.asarray(x['sza'])
  cf=x['cloud']
  if 'cloud_tau' in x:
   native=float(cloud[0][:,9].sum())
   if native<=0:self.invalid[k]='no_native_cloud_for_normalized_scan';return None
   cf=x['cloud_tau']/native
  co=(cloud[0]*cf,*cloud[1:]);ctau=float(co[0][:,9].sum())
  # Cache only the physically prescribed state; no aerosol parameter in off.
  bgkey=(x['variant'],cf if np.any(cloud[0]>0) else 0.,x['offset'],x['sza'])
  off,of=self.runflux(('off',bgkey),inp,optics(bm),co)
  onkey=(bgkey,x['load'],x['absorption'],x['pure'],x['dg'],x['height'],x['target_optics'])
  on,onf=self.runflux(('on',onkey),inp,aero,co)
  out=dict(params=x,cloud_tau_visible=ctau,flux_on=onf,flux_off=of)
  for loc in ['toa','sfc','atm']:
   out[loc+'_on']=on[loc];out[loc+'_off']=off[loc];out[loc+'_D']=on[loc]-off[loc]
  assert abs(out['toa_D']-out['sfc_D']-out['atm_D'])<1e-9
  if x['load']==0:
   e=max(abs(out[loc+'_D']) for loc in ['toa','sfc','atm']);self.checks['zero_target_max_error']=max(self.checks['zero_target_max_error'],e);assert e<1e-9
  z=self.col['height_level_m'];f=self.frames[of]
  for name,h in [('native',0.),('shifted',x['height'])]:
   target_z=float(self.row['target_bottom_m'])+h;idx=int(np.argmin(abs(z-target_z)));err=abs(float(z[idx])-target_z)
   self.checks['interface_error_m']=max(self.checks['interface_error_m'],err)
   assert err<1e-6
   down=float(f['down'][idx]);up=float(f['up'][idx]);out[f'reflection_{name}_down']=down;out[f'reflection_{name}_up']=up
   out[f'reflection_{name}']=up/down if down>=1 else None
  out['target_tau_visible']=float(changed[0][:,9].sum());out['target_ssa_visible']=float(changed[1][:,9].sum()/changed[0][:,9].sum()) if changed[0][:,9].sum()>0 else None
  out['target_g_visible']=float(changed[2][:,9].sum()/changed[1][:,9].sum()) if changed[1][:,9].sum()>0 else None
  out['target_moments_14bands']={name:a.sum(axis=0).tolist() for name,a in zip(['tau','scattering','scattering_g'],changed)}
  self.results[k]=out;return out
 def save_flux(self,path):
  a={'height_level_m':self.col['height_level_m'],'pressure_level_pa':self.col['pressure_level_pa']}
  for key,r in self.frames.items():
   for component in ['up','down','heating_k_day']:a[key+'_'+component]=r[component]
  np.savez_compressed(path,**a)
def compare(a,b,anchor=None):
 assert set(a.results)==set(b.results) and a.invalid==b.invalid
 flux=effect=contrast=0.;diffs={loc:[] for loc in ['toa','sfc','atm']}
 for k,v in a.results.items():
  other=b.results[k]
  for loc in ['toa','sfc','atm']:
   for lab in ['on','off']:flux=max(flux,abs(v[loc+'_'+lab]-other[loc+'_'+lab]))
   dd=v[loc+'_D']-other[loc+'_D'];effect=max(effect,abs(dd));diffs[loc].append(dd)
   if anchor and anchor in a.results:
    contrast=max(contrast,abs(dd-(a.results[anchor][loc+'_D']-b.results[anchor][loc+'_D'])))
  for name in ['reflection_native_down','reflection_native_up','reflection_shifted_down','reflection_shifted_up']:
   flux=max(flux,abs(v[name]-other[name]))
 for loc,values in diffs.items():
  if values:contrast=max(contrast,max(values)-min(values))
  for c in [0,1]:
   keys=[f'L{l:g}_s{s:g}_c{c:g}' for l,s in [(2,1.2),(.5,1.2),(2,.8),(.5,.8)]]
   if all(k in a.results for k in keys):
    interaction=sum(sign*(a.results[k][loc+'_D']-b.results[k][loc+'_D']) for sign,k in zip([1,-1,-1,1],keys));contrast=max(contrast,abs(interaction))
 return dict(flux_max=flux,effect_max=effect,contrast_max=contrast)
def accepted(errors):return errors['flux_max']<=.1 and errors['effect_max']<=.05 and errors['contrast_max']<=.05
def stable_sign(coarse,fine,epsilon=.05):
 if min(coarse,fine)-epsilon>0:return 1
 if max(coarse,fine)+epsilon<0:return -1
 return 0
