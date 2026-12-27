from pathlib import Path
import numpy as np,pandas as pd,json
P=Path(__file__).resolve().parent
data=P.parent/'tmp/dec16_ar'
allx=pd.read_csv(data/'results/summary.csv')
idx=allx.binc.isin([-10,-5,0,5]).to_numpy()
x=allx[idx].reset_index(drop=True)
n=x.binc.to_numpy()==0
w=x.date_weight.to_numpy()
assert n.sum()==82 and x.shape[0]==279
def q(y,mask,prob=.5):
 z=y[mask];a=w[mask];i=z.argsort(kind='stable');b=a[i].cumsum()
 return z[i[np.searchsorted(b,b[-1]*np.asarray(prob))]]
def summarize(a,mask):
 toa,ab,inside,below=a.T
 ok=(inside>.1)&mask
 return dict(N=sum(mask),eligible=sum(ok),pos=sum(mask&(inside>0)),neg=sum(mask&(below<0)),netneg=sum(mask&(below+ab<0)),below=q(-100*below/inside,ok),net=q(-100*(below+ab)/inside,ok),gain=q(inside,mask),loss=q(-below,mask))
def load(which):
 files=[]
 for pid in x.profile_id:
  with np.load(P/which/(pid+'.npz')) as z:files.append(dict(z))
 return {k:np.stack([f[k] for f in files]) for k in files[0]}
def save(d,k):pd.DataFrame(d).to_csv(P/(k+'.csv'),index=False,float_format='%.10g')
def ssa():
 ar=load('ssa')
 d=ar['delta'];c=ar['coarse']
 assert np.isfinite(d).all() and np.isfinite(c).all()
 print('baseline err',ar['err'].max(),'grid',ar['grid'].max(),'refined',sum(ar['fac']!=x.base_factor),'achieved',np.abs(ar['achieved']-ar['goals']).max())
 assert np.max(abs(d[:,1,:]-x[['D_fine','above','within','below']].values))<1e-7
 groups=np.where(np.minimum(d[:,:,0],c[:,:,0])>.05,1,np.where(np.maximum(d[:,:,0],c[:,:,0])<-.05,-1,0))
 assert np.array_equal(groups[:,1],x.native_sign)
 exact=x.target_ssa_visible.to_numpy()<=.98
 print('clipped',np.sum(~exact),np.sum(~exact&n))
 rows=[];tr=[]
 for name,mask in [('All',idx[idx]),('NZ',n),('BothAll',exact),('BothNZ',exact&n),('M10',x.binc.values==-10),('M5',x.binc.values==-5),('P5',x.binc.values==5)]:
  for j,step in enumerate([-.02,0,.02]):
   g=groups[:,j]
   rows.append(dict(group=name,shift=step,**summarize(d[:,j],mask),C=sum(mask&(g==-1)),Z=sum(mask&(g==0)),W=sum(mask&(g==1)),warm=np.average(g[mask]==1,weights=w[mask])*100,flips=sum(mask&(g!=groups[:,1]))))
   for lab in [-1,0,1]:
    h=mask&(groups[:,1]==lab)
    tr.append(dict(group=name,shift=step,cls=lab,C=sum(h&(g==-1)),Z=sum(h&(g==0)),W=sum(h&(g==1))))
 print(pd.DataFrame(rows[:12]).round(4).to_string(index=False))
 print(pd.DataFrame(tr[:9]).to_string(index=False))
 save(rows,'ssa_stats');save(tr,'transitions')
 y=x[['profile_id','date','date_weight','binc','target_ssa_visible','native_sign']].copy()
 for j,lab in enumerate(['minus','base','plus']):
  y[lab+'_ssa']=ar['achieved'][:,j];y[lab+'_class']=groups[:,j];y[lab+'_coarse_D']=c[:,j,0]
  for i,var in enumerate(['D','above','within','below']):y[lab+'_'+var]=d[:,j,i]
 y['grid_error']=ar['grid'];y['max_replay_error']=ar['err'];y.to_csv('ssa_profiles.csv',index=False)
if __name__=='__main__':ssa()
