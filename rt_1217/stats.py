from analyze import *
def fixed():
 ar=load('ssa');d=ar['delta'];same=np.all(d[:,:,2]>.1,axis=1)
 r=[]
 for label,mask in [('SameAll',same),('SameNZ',same&n)]:
  for j,step in enumerate([-.02,0,.02]):
   r.append(dict(group=label,shift=step,**summarize(d[:,j],mask)))
 save(r,'common')
 print(pd.DataFrame(r).round(4).to_string(index=False))
 for a in (n&~same,n&(d[:,2,2]<0)):
  print(x[a][['profile_id','target_ssa_visible']]);print(d[a,2])
 print('dates',x.date.nunique())
 print('shift clipped',np.min(ar['goals'][:,2]-ar['goals'][:,1]))
def mc():
 ar=load('mc')
 d=ar['delta']
 assert d.shape==(279,1000,4) and np.isfinite(d).all()
 print('grid max',ar['grid'].max(),'refined',sum(ar['fac']!=ar['orig']),'replay error',ar['err'].max(),'first 200 final diff',ar['changes'].max(),'seconds',np.median(ar['seconds']))
 print('number of seeds',len(set(ar['seed'])))
 assert np.unique(ar['seed']).size==279
 old=np.load(data/'data/draws.npz')
 assert np.array_equal(old['profile_id'][idx],x.profile_id)
 print('200 max delta',abs(d[:,:200]-old['delta'][idx]).max())
 np.savez_compressed('ensemble.npz',profile_id=x.profile_id.to_numpy(str),weight=w,bin_center=x.binc.to_numpy()/10,delta=d,inputs=ar['draws'],seeds=ar['seed'],grid_factor=ar['fac'],grid_error=ar['grid'],replay_error=ar['err'])
 t,u,i,b=d.transpose(2,0,1);net=-u-b
 ef=[t,i,b,net]
 med=[];summary=[];cv=[];sel=[];bins=[];drift=[]
 per=x[['profile_id','date','date_weight','binc']].copy()
 near=(t>=-.05)&(t<.05)
 for draw in range(1000):
  mask=n&(i[:,draw]>.1)
  med.append(dict(eligible=mask.sum(),fraction=q(-100*b[:,draw]/i[:,draw],mask),netfrac=q(100*net[:,draw]/i[:,draw],mask)))
 med=pd.DataFrame(med)
 med.to_csv('medians.csv',index=False)
 for steps in (200,500,1000):
  within=ef[1][:,:steps];below=ef[2][:,:steps]
  lo,hi=np.quantile(within,[.025,.975],axis=1)
  up=np.quantile(below,.975,axis=1)
  nlo=np.quantile(net[:,:steps],.025,axis=1)
  tl,th=np.quantile(t[:,:steps],[.025,.975],axis=1)
  for label,mask in [('Near',n),('Four',idx[idx])]:
   row=dict(group=label,N=steps,within=sum(mask&(lo>0)),below=sum(mask&(up<0)),both=sum(mask&(lo>0)&(up<0)),net=sum(mask&(nlo>0)),span=sum(mask&(tl<=0)&(th>=0)),stay=100*np.average(near[mask,:steps].mean(1),weights=w[mask]),stable=sum(mask&((tl>.1)|(th<-.1))))
   summary.append(row)
   for name,z in zip(['toa','within','below','net'],ef):
    cur=np.quantile(z[:,:steps],[.025,.975],axis=1)
    fin=np.quantile(z,[.025,.975],axis=1)
    for j,k in enumerate(['lo','hi']):
     err=abs(cur[j]-fin[j])
     per[f'{name}_{k}_{steps}']=cur[j]
     drift.append(dict(group=label,N=steps,variable=name,tail=k,median=q(err,mask),p90=q(err,mask,.9),worst=err[mask].max()))
  for name,num in [('fraction',-below),('netfrac',net[:,:steps])]:
   md=med[name].values[:steps]
   z=np.where(within>.1,100*num/within,np.nan)
   low,high=np.nanquantile(z,[.025,.975],axis=1)
   cv.append(dict(metric=name,N=steps,mn=med.eligible[:steps].min(),mx=med.eligible[:steps].max(),median=np.median(md),lo=np.quantile(md,.025),hi=np.quantile(md,.975),width=q(high-low,n)))
   for mask,k in [(n,'fixed'),(idx[idx],'all')]:
    keep=mask[:,None]&near[:,:steps]&(within>.1);ww=np.broadcast_to(w[:,None],keep.shape)[keep]
    o=z[keep].argsort();s=ww[o].cumsum()
    sel.append(dict(metric=name,N=steps,origin=k,pooled=z[keep][o[np.searchsorted(s,.5*s[-1])]],eligible=sum(keep.any(1)),draws=keep.sum()))
  stable_count=0
  for center in (-10,-5,0,5):
   mask=x.binc.to_numpy()==center
   a=x.within.to_numpy();base=q(a,mask);s=q(a,mask,.9)-q(a,mask,.1)
   l,m,h=np.quantile(within,[.1,.5,.9],axis=1)
   sign=((l-m+a-base)>0)|((h-m+a-base)<0)
   stable_count+=sum(mask&sign)
   bins.append(dict(center=center/10,N=steps,count=sum(mask),days=x[mask].date.nunique(),spread=s,mc=q(h-l,mask),ratio=100*q(h-l,mask)/s,sign=sum(mask&sign),share=100*w[mask&sign].sum()/w[mask].sum(),positive=sum(mask&(lo>0)),negative=sum(mask&(up<0)),span=sum(mask&(tl<=0)&(th>=0))))
  print('stability',steps,stable_count)
 for r,k in [(cv,'convergence'),(summary,'signs'),(bins,'bins'),(sel,'reselection'),(drift,'drift')]:
  save(r,k)
  if k not in ['drift']:print(pd.DataFrame(r).round(4).to_string(index=False))
 per.to_csv('mc_profiles.csv',index=False)
 print(per[per.profile_id.isin(['20250823_07023D_3648','20250627_06136D_4393'])][['profile_id','toa_lo_1000','toa_hi_1000','within_lo_1000','within_hi_1000']])
 print('smallest lower',lo.min(),lo[n].min(),'largest upper below',up[n].max())
if __name__=='__main__':
 fixed()
 if len(list(Path('mc').glob('*.npz')))==279:mc()
