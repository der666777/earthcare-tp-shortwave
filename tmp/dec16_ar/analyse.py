"""Reproduce the layer partition diagnostics from the deposited derived tables.
Run with Python 3, numpy, pandas and scipy. All flux and absorption changes are in W m^-2.
A positive fraction denotes cancellation. Negative and >100% values are retained.
"""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from functools import partial
root=Path(__file__).resolve().parent
s=root/'data'; out=root/'results';out.mkdir(exist_ok=True)
def put(y,name):
    df=pd.DataFrame(y)
    df.to_csv(out/(name+'.csv'),index=False)
    return df
def wq(y,w,prob=(.1,.5,.9)):
    y=np.asarray(y);w=np.asarray(w)
    i=np.argsort(y,kind='stable')
    f=w[i].cumsum()
    return y[i][np.searchsorted(f,np.array(prob)*f[-1])]
def mw(a,y):return np.average(y,weights=a.date_weight,axis=0)
def qm(a,y):return wq(y,a.date_weight,.5)
def resample(days,n=2000,seed=20261210):
    labs=pd.Index(pd.unique(days))
    return labs,np.random.default_rng(seed).multinomial(len(labs),np.repeat(1/len(labs),len(labs)),size=n)
def res_q(a,y,r,pr=.5):
    labs,counts=r
    i=np.argsort(np.asarray(y),kind='stable')
    vals=np.asarray(y)[i]
    pos=labs.get_indexer(a.date)[i]
    assert min(pos)>=0
    f=np.cumsum(counts[:,pos]*a.date_weight.values[i],axis=1)
    return np.where(f[:,-1]>0,vals[(f>=pr*f[:,[-1]]).argmax(axis=1)],np.nan)
def res_mean(a,y,r):
    labs,counts=r;idx=labs.get_indexer(a.date)
    den=np.bincount(idx,weights=a.date_weight,minlength=len(labs))
    num=np.bincount(idx,weights=a.date_weight*np.asarray(y),minlength=len(labs))
    return counts@num/(counts@den)
def ci(y):return np.nanquantile(y,[.025,.975])
def classify(d,d2,t=.05):
    return np.where((d>t)&(d2>t),1,np.where((d< -t)&(d2< -t),-1,0))
x=pd.read_csv(s/'profiles.csv')
sel=pd.read_csv(s/'selection.csv')
assert (sel.native_sign==classify(sel.D,sel.D_fine)).all()
assert (x.native_sign==classify(x.D,x.D_fine)).all()
assert set(x.profile_id)==set(sel.query('strict').profile_id)
assert np.max(abs(x.within+x.above+x.below-x.atm_fine))<1e-8
assert np.max(abs(x.D_fine-x.sfc_fine-x.atm_fine))<1e-8
x['loss']=-x.below;x['net']=x.within-x.atm_fine
x['fraction']=100*x.loss/x.within;x['netfrac']=100*x.net/x.within
x['thickness']=x.target_top_m-x.target_bottom_m
x['extra']=x.below-x.pure_below
x['pure_ratio']=100*x.pure_below/x.below
x['base_down_extra']=x.base_down_base-x.pure_down_base
x['pure_change']=x.within-x.pure_within
x['total_surface_loss']=-x.sfc_fine
x['binc']=np.floor((x.D_fine+.05)/.1).astype(int)
assert (x.binc.eq(0)==x.native_sign.eq(0)).all()
x['top_gain']=x.above>0
x['loss_only']=(x.below<0)&(x.net<=0)
x['joint']=(x.below<0)&(x.within>0)
x['offset']=x.net>0
x['both']=x.joint&x.offset
x['within_pos']=x.within>0
x['pure_loss']=x.pure_below<0
x['down_decrease']=x.base_down_base<0
x['amplified']=x.extra<0
x['in_both']=(x.joint)&(x.pure_loss)
x['grid_in']=x.within-x.coarse_within
x['grid_below']=x.below-x.coarse_below
x['grid_net']=x.net+x.coarse_below+x.coarse_above
x['grid_toa']=x.D_fine-x.D
x['grid_flip']=(x.net>0)!=((x.coarse_below+x.coarse_above)<0)
x['grid_bflip']=(x.below>0)!=(x.coarse_below>0)
x['grid_iflip']=(x.within>0)!=(x.coarse_within>0)
m=np.load(s/'draws.npz')
assert np.array_equal(x.profile_id,m['profile_id'])
toa,u,i,l=m['delta'].transpose(2,0,1)
net=-(l+u)
for v,y in [('toa',toa),('above',u),('within',i),('below',l),('net',net)]:
    for k,val in zip(['q025','q10','q50','q90','q975'],np.quantile(y,[.025,.1,.5,.9,.975],axis=1)):
        x[v+'_'+k]=val
x['mc_group']=np.where(x.toa_q025>.10,1,np.where(x.toa_q975<-.10,-1,0))
x['stable']=x.mc_group!=0
assert (x.loc[x.stable,'mc_group']==x.loc[x.stable,'native_sign']).all()
x['mc_positive']=x.within_q025>0
x['mc_negative']=x.below_q975<0
x['mc_opposed']=x.mc_positive&x.mc_negative
x['mc_net']=x.net_q025>0
x['mc_negative_once']=np.min(i,axis=1)<0
x['valid_draws']=(i>.1).sum(1)
for k,y in [('fraction',-l),('netfrac',net)]:
    z=np.where(i>.1,100*y/i,np.nan)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        a1,a2,a3=np.nanquantile(z,[.025,.5,.975],axis=1)
    x['MC_'+k]=a2;x['width_'+k]=a3-a1
a=x[x.native_sign==0].copy()
assert len(a)==82 and len(x)==2883 and a.date.nunique()==46
b=x[x.binc.isin([-10,-5,0,5])]
assert len(b)==279
groups={'Strict':x,'Cooling':x[x.native_sign<0],'Near zero':a,'Warming':x[x.native_sign>0],'Four bins':b}
counts=[];results=[];checks=[];scenarios=[]
for name,d in groups.items():
    r=resample(d.date)
    for key in ['within_pos','joint','top_gain','offset','loss_only','both','pure_loss','in_both','amplified','down_decrease','mc_positive','mc_negative','mc_opposed','mc_net','mc_negative_once','stable','grid_flip','grid_bflip','grid_iflip','max_in_layer']:
        y=d[key].to_numpy(dtype=float)
        lo,hi=ci(res_mean(d,y,r)*100)
        counts.append(dict(group=name,n=len(d),days=d.date.nunique(),metric=key,count=int(y.sum()),pct=mw(d,y)*100,lo=lo,hi=hi))
    for key in ['above','within','below','atm_fine','net','fraction','netfrac','pure_below','pure_within','extra','base_down_base','base_up_base','pure_down_base','pure_up_base','base_down_extra','pure_change','total_surface_loss','pure_ratio','MC_fraction','MC_netfrac','width_fraction','width_netfrac','clear_below']:
        sub=d[d.within>.1] if key in ['fraction','netfrac'] else d
        if 'MC_' in key or 'width_' in key:sub=sub[sub[key].notna()]
        yy=sub[key]
        q=wq(yy,sub.date_weight)
        lo,hi=ci(res_q(sub,yy,r))
        ml,mh=ci(res_mean(sub,yy,r))
        results.append(dict(group=name,n=len(sub),days=sub.date.nunique(),variable=key,p10=q[0],median=q[1],p90=q[2],lo=lo,hi=hi,mean=mw(sub,yy),ml=ml,mh=mh,min=yy.min(),max=yy.max()))
    for v in ('grid_in','grid_below','grid_net','grid_toa'):
        checks.append(dict(sample=name,metric=v,median=qm(d,abs(d[v])),max=abs(d[v]).max()))
    for label in ['base','coarse','weak','strong','half','double','pure','clear']:
        c=d[label+'_within'];low=d[label+'_below'];top=d[label+'_above'];t=d[label+'_toa']
        subset=c>.1
        fr=(-100*low/c)[subset];nt=(-100*(low+top)/c)[subset]
        sr=label not in ('clear','pure') and subset.sum()>0
        scenarios.append(dict(sample=name,scenario=label,n=len(d),days=d.date.nunique(),nFR=int(subset.sum()),gain=sum(c>0),loss=sum(low<0),netloss=sum(low+top<0),medianGain=qm(d,c),meanGain=mw(d,c),medianBelow=qm(d,low),meanBelow=mw(d,low),belowFrac=qm(d[subset],fr) if sr else np.nan,netFrac=qm(d[subset],nt) if sr else np.nan,meanDown=mw(d,d[label+'_down_base']),meanUp=mw(d,d[label+'_up_base']),near=sum((t>=-.05)&(t<.05))))
put(counts,'counts');put(results,'estimates');put(checks,'grid');put(scenarios,'configurations')
print('group diagnostics done',flush=True)
qa=[]
for th in [.02,.05,.10]:
    for name,d in [('Full',sel),('Strict',sel[sel.strict]),('Known',sel[sel.atl_support_status!='unknown'])]:
        y=classify(d.D,d.D_fine,th)
        qa.append(dict(sample=name,threshold=th,n=len(d),days=d.date.nunique(),cool=mw(d,y==-1)*100,neutral=mw(d,y==0)*100,warm=mw(d,y==1)*100))
put(qa,'classifications')
rows=[]
for th in [.02,.05,.1]:
    d=x[(x.D_fine>=-th)&(x.D_fine<th)]
    for label,w in [('Inherited',d.date_weight),('Equal dates',1/d.groupby('date').date.transform('size')),('Equal columns',np.ones(len(d)))]:
        h=d.assign(date_weight=w)
        for floor in ([0,.1,.25,.5] if label=='Inherited' else [.1]):
            f=h[h.within>floor]
            r=resample(f.date)
            ro=dict(range=th,weight=label,cutoff=floor,n=len(h),dates=h.date.nunique(),joint=int(h.joint.sum()),offset=int(h.offset.sum()),usable=len(f),usedates=f.date.nunique(),max_date=100*f.groupby('date').date_weight.sum().max()/f.date_weight.sum())
            for k in ['fraction','netfrac']:
                ro[k]=qm(f,f[k]);ro[k+'_lo'],ro[k+'_hi']=ci(res_q(f,f[k],r))
            rows.append(ro)
put(rows,'subsets')
loo=[]
for day,f in a.groupby('date'):
    t=a[a.date!=day]
    loo.append(dict(day=day,n=len(f),weight=100*f.date_weight.sum()/a.date_weight.sum(),below=qm(t,t.fraction),net=qm(t,t.netfrac)))
put(loo,'leave_one_day')
rows=[];r=resample(a.date)
for k in ['thickness','target_tau_visible','reflection_native']:
    q25,q75=wq(a[k],a.date_weight,[.25,.75])
    lo=a[a[k]<=q25];hi=a[a[k]>=q75]
    for metric in ['within','loss','fraction','netfrac']:
        lb,hb=ci(res_q(hi,hi[metric],r)-res_q(lo,lo[metric],r))
        rows.append(dict(metric=metric,grouping=k,q25=q25,q75=q75,n1=len(lo),n2=len(hi),d1=lo.date.nunique(),d2=hi.date.nunique(),v1=qm(lo,lo[metric]),v2=qm(hi,hi[metric]),l=lb,h=hb))
put(rows,'quartile')
rows=[]
for width in [.05,.1,.15]:
    for center,d in x.groupby(np.floor((x.D_fine+width/2)/width).astype(int)):
        if len(d)<30 or d.date.nunique()<10:continue
        med=qm(d,d.within)
        ro=dict(width=width,center=round(center*width,4),n=len(d),days=d.date.nunique(),share=100*d.date_weight.sum()/x.date_weight.sum())
        for k in ['within','above','below','total_surface_loss','atm_fine']:
            q=wq(d[k],d.date_weight)
            ro[k]=q[2]-q[0]
        ro['within_mc']=qm(d,d.within_q90-d.within_q10)
        ro['width_ratio']=100*ro['within_mc']/ro['within']
        for label,shift in [('centered',d.within-d.within_q50),('raw',0)]:
            same=((d.within<med)&(d.within_q90+shift<med))|((d.within>med)&(d.within_q10+shift>med))
            ro[label+'_n']=same.sum();ro[label+'_pct']=100*mw(d,same)
        ro['mc_pos']=sum(d.mc_positive);ro['mc_neg']=sum(d.mc_negative);ro['mc_joint']=sum(d.mc_opposed)
        ro['mc_toa_span']=sum((d.toa_q025<=0)&(d.toa_q975>=0))
        rows.append(ro)
put(rows,'bins')
rows=[]
for n,sl in [('first100',slice(0,100)),('last100',slice(100,200)),('all200',slice(None))]:
    for key,v,sign in [('within',i,1),('below',l,-1),('net',net,1)]:
        orig=np.quantile(v,[.025,.975],axis=1);trial=np.quantile(v[:,sl],[.025,.975],axis=1)
        for group,d in groups.items():
            e=np.abs(trial-orig)[:,d.index]
            cr=(trial[0]>0 if sign==1 else trial[1]<0)[d.index]
            rows.append(dict(subset=group,metric=key,draws=n,n=len(d),pass_n=sum(cr),lo_med=qm(d,e[0]),hi_med=qm(d,e[1]),lo_max=e[0].max(),hi_max=e[1].max()))
put(rows,'draw_halves')
rows=[]
for label,d in [('Baseline near zero',a),('All strict',x)]:
    idx=d.index.to_numpy()
    selnear=(toa[idx]>=-.05)&(toa[idx]<.05)
    for which,cond in [('All draws',np.ones_like(selnear)),('Near-zero draws',selnear)]:
        eligible=cond&(i[idx]>.1)
        w=np.broadcast_to(d.date_weight.to_numpy()[:,None],cond.shape)
        f=-100*l[idx][eligible]/i[idx][eligible];g=100*net[idx][eligible]/i[idx][eligible]
        rows.append(dict(group=label,keep=which,columns=int(cond.any(1).sum()),days=d[cond.any(1)].date.nunique(),draws=cond.sum(),draw_pct=100*w[cond].sum()/w.sum(),usable=eligible.sum(),included_columns=eligible.any(1).sum(),joint_pct=100*w[cond&(i[idx]>0)&(l[idx]<0)].sum()/w[cond].sum(),below=wq(f,w[eligible],.5),net=wq(g,w[eligible],.5)))
put(rows,'draw_restriction')
print('data checks complete',flush=True)
x.to_csv(out/'summary.csv',index=False)
