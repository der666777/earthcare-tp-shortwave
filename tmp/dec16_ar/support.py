"""Supplementary robustness checks. No retrieval or radiative-transfer calls."""
import numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from pathlib import Path
root=Path(__file__).resolve().parent
# Use the analysis functions without rerunning the first script.
from common import *
x=pd.read_csv(out/'summary.csv')
a=x[x.native_sign==0]
g=x[x.native_sign!=0]
rr=[]
for name,d in [('Strict',x),('Near zero',a),('Cooling',x[x.native_sign<0]),('Warming',x[x.native_sign>0])]:
    r=resample(d.date)
    for key1,key2 in [('pure_below','below'),('clear_below','below'),('pure_within','within')]:
        z=100*res_mean(d,d[key1],r)/res_mean(d,d[key2],r)
        lo,hi=ci(z)
        rr.append(dict(group=name,test=key1,ref=key2,ratio=100*mw(d,d[key1])/mw(d,d[key2]),lo=lo,hi=hi))
put(rr,'ratio_of_means')
# Re-evaluate model sensitivity to cutoffs, rare types and covariates.
cnt=x.dominant_type.value_counts()
x['tg']=x.dominant_type.where(x.dominant_type.map(cnt)>=30,'other')
ans=[]
for th in [.02,.05,.1]:
    y=classify(x.D,x.D_fine,th)
    for reduced in [False,True]:
        for adj in [False,True]:
            d=x[(y!=0)&(~x.tg.eq('other') if reduced else True)].copy()
            m=d.tg
            cols=[np.ones(len(d)),(d.reflection_native-.5)/.1]
            cats=pd.get_dummies(m,drop_first=True,dtype=float)
            cols.extend(cats[v] for v in cats)
            if adj:
                cols.extend([(d.solar_zenith_deg-50)/10,np.log1p(d.cloud_tau_visible)-2])
            X=np.column_stack(cols)
            w=d.date_weight.to_numpy(copy=True);w*=len(d)/w.sum()
            target=(y[d.index]==1).astype(float)
            def loss(par):
                eta=X@par
                return w@(np.logaddexp(0,eta)-target*eta),X.T@(w*(expit(eta)-target))
            fit=minimize(loss,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',options={'gtol':1e-9,'ftol':2e-15,'maxiter':3000})
            for it in range(6):
                pr=expit(X@fit.x)
                fisher=X.T@((w*pr*(1-pr))[:,None]*X)
                if abs(loss(fit.x)[1]).max()<1e-8: break
                fit.x-=np.linalg.solve(fisher,loss(fit.x)[1])
            fit.jac=loss(fit.x)[1]
            assert abs(fit.jac).max()<1e-6
            prob=expit(X@fit.x)
            info=X.T@((w*prob*(1-prob))[:,None]*X)
            bread=np.linalg.inv(info)
            score=pd.DataFrame((w*(target-prob))[:,None]*X,index=d.date).groupby(level=0).sum().values
            nd=len(score)
            se=np.sqrt((bread@(score.T@score)@bread)[1,1]*nd/(nd-1))
            est,lo,hi=np.exp(fit.x[1]+np.array([0,-1.96,1.96])*se)
            ans.append(dict(cutoff=th,rare_excluded=reduced,plus_sza_cloud=adj,n=len(d),days=nd,events=int(target.sum()),OR=est,lower=lo,upper=hi,max_abs_grad=abs(fit.jac).max(),condition=np.linalg.cond(info)))
put(ans,'odds')
def weighted_corr(d):
    dat=d[['reflection_native','target_ssa_visible','solar_zenith_deg','cloud_tau_visible']]
    cov=np.cov(dat.T,aweights=d.date_weight)
    z=np.sqrt(np.diag(cov));corr=cov/np.outer(z,z)
    return pd.DataFrame(corr,index=dat.columns,columns=dat.columns)
weighted_corr(g).to_csv(out/'correlations.csv')
# Estimate the reflectance threshold at 50% warming probability
v=(g.target_ssa_visible.to_numpy()-.94)/.03
X=np.column_stack([np.ones(len(g)),g.reflection_native.to_numpy(),v,v*v])
w=g.date_weight.to_numpy(copy=True);w/=w.sum()
target=(g.native_sign>0).to_numpy(float)
def nll(c):
    z=X@c
    return w@(np.logaddexp(0,z)-target*z),X.T@(w*(expit(z)-target))
fit=minimize(nll,np.zeros(4),jac=True,method='BFGS',options={'gtol':1e-10,'maxiter':2000})
assert abs(fit.jac).max()<1e-7
def crit(om,beta):
    aa=beta*om;bb=2*(1-om)
    return 2*aa/(2*aa+bb+np.sqrt(bb*bb+4*aa*bb))
cur=pd.read_csv(s/'strict_threshold_curves.csv')
v=(cur.ssa-.94)/.03
assert np.max(abs(-(fit.x[0]+fit.x[2]*v+fit.x[3]*v*v)/fit.x[1]-cur.fitted_R))<.0001
np.savetxt(out/'logistic.txt',fit.x)
cc=[]
for beta in [.1,.2,.3,.4,.5]:
    pred=g.reflection_native>crit(g.target_ssa_visible,beta)
    right=(g.native_sign==1)==pred
    lab=g.native_sign>0
    cc.append(dict(beta=beta,n=len(g),agreement=100*mw(g,right),correct=sum(right),warm=100*mw(g[lab],right[lab]),cool=100*mw(g[~lab],right[~lab])))
    cur[f'R_beta{beta:.1f}']=crit(cur.ssa,beta)
put(cc,'thinlayer');put(cur,'curves')
# Column peak heights and profiles expressed in layer coordinates.
# Daily means first, as for the altitude profiles. Resample 7-day blocks of calendar days.
axis=pd.date_range('2024-12-01','2025-11-30')
weeks=np.arange(len(axis))//7;nwk=weeks.max()+1
draws=np.random.default_rng(20261119).multinomial(nwk,np.repeat(1/nwk,nwk),size=5000)
def byday(d,y):
    y=np.asarray(y)
    df=pd.DataFrame(y,index=pd.to_datetime(d.date.astype(str),format='%Y%m%d'))
    avg=df.groupby(level=0).mean()
    wk=weeks[axis.get_indexer(avg.index)]
    a=avg.groupby(wk).sum().reindex(range(nwk),fill_value=0)
    c=avg.groupby(wk).count().reindex(range(nwk),fill_value=0)
    den=draws@c.values
    boot=np.divide(draws@a.values,den,where=den>0,out=np.full_like(den,np.nan,dtype=float))
    return np.column_stack([avg.mean(),np.nanquantile(boot,[.025,.975],axis=0).T,df.count(),avg.count()])
v=np.load(s/'height.npz')
assert np.array_equal(x.profile_id,v['profile_id'])
vert=pd.read_csv(s/'strict_vertical_profiles.csv')
for key,arr in [('delta_heat','delta_H'),('delta_net','delta_F')]:
    q=byday(x,v[arr])
    existing=vert[vert.variable.eq(key)][['mean','lo','hi']].values
    assert np.nanmax(abs(q[:,:3]-existing))<1e-6
eta=[];etaqc=[];peaks=[];outer=[]
lmt=wq(x.thickness,x.date_weight,[.25,.75])
for name,d in [('Strict',x),('Near zero',a),('Thin',x[x.thickness<=lmt[0]]),('Thick',x[x.thickness>=lmt[1]]),('Ten cells',x[x.target_layers>=10])]:
    for tag,k in [('base',5),('base',10),('base',20),('coarse',10)]:
        vals=d.filter(regex=f'^{tag}_eta{k}_').values
        assert vals.shape==(len(d),k)
        case=byday(d,vals)
        ind=vals.argmax(1)
        w=1/d.groupby('date').profile_id.transform('size')
        peak=(ind+.5)/k
        rel=wq(peak,w,[.25,.5,.75])
        hist=byday(d,(ind[:,None]==np.arange(k))*100.)
        diff=byday(d,vals[:,-1]-vals[:,0])[0]
        contrast=byday(d,vals[:,-1]-vals[:,k//2-1:k//2+1].mean(1))[0]
        eta_row=dict(group=name,grid=tag,k=k,n=len(d),days=d.date.nunique(),q25=rel[0],med=rel[1],q75=rel[2],low=case[0,0],high=case[-1,0],diff=diff[0],lo=diff[1],hi=diff[2],contrast=contrast[0],peakbin=case[:,0].argmax()+1,top_pct=hist[-1,0],base_pct=hist[0,0],cut1=lmt[0],cut3=lmt[1],inside_n=d.max_in_layer.sum(),inside_pct=100*np.average(d.max_in_layer,weights=w))
        etaqc.append(eta_row)
        for j,val in enumerate(case):
            eta.append(dict(group=name,grid=tag,k=k,index=j,eta=(j+.5)/k,mean=val[0],lo=val[1],hi=val[2],n=int(val[3]),days=int(val[4]),peak_n=(ind==j).sum(),peak_pct=hist[j,0],p_lo=hist[j,1],p_hi=hist[j,2]))
        if k==10 and name=='Strict' and tag=='base':
            for key,idx in zip(d.profile_id,ind):peaks.append(dict(profile_id=key,eta=(idx+.5)/k))
    for vname in ['above','below']:
        outerarr=d.filter(regex='^'+vname+'_H').values
        z=byday(d,outerarr)
        for j,val in enumerate(z):
            outer.append(dict(group=name,region=vname,mid_m=(j+.5)*250-(1000 if vname=='below' else 0),mean=val[0],lo=val[1],hi=val[2],n=int(val[3]),days=int(val[4])))
put(eta,'eta');put(etaqc,'resolution');put(peaks,'peaks');put(outer,'outside')
# Paired grid agreement
a10=x.filter(regex='^base_eta10_').to_numpy();b10=x.filter(regex='^coarse_eta10_').to_numpy()
print('maxima agree',sum(a10.argmax(1)==b10.argmax(1)), 'median abs',np.median(abs(a10-b10)), 'all extrema',np.max(abs(a10-b10)))
# Satellite domain comparisons
q=pd.read_csv(s/'domains.csv')
assert len(q)==950
c=q[q.upward_residual_wm2.notna()&q.domain_observation_high].copy()
assert len(c)==471
assert np.allclose(c.selected_along_coverage,c.valid_model_along_coverage)
print('domain',len(c),q.selected_along_coverage.median(),q.valid_model_along_coverage.median())
rows=[]
for low,high in [(0,1.01),(0,.1),(.1,.25),(.25,.5),(.5,.8),(.8,1.01)]:
    z=c[(c.valid_model_along_coverage>=low)&(c.valid_model_along_coverage<high)]
    rows.append(dict(lo=low,hi=high,domains=len(z),dates=z.date.nunique(),rmsd=np.sqrt(z.upward_residual_wm2.pow(2).groupby(z.date).mean().mean())))
put(rows,'bma')
print('complete')