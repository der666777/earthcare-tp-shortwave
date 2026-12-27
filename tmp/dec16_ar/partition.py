"""Vertical partition of the four existing radiative configurations and ancillary statistics."""
from common import *
from scipy.optimize import linprog
x=pd.read_csv(out/'summary.csv')
p=pd.read_csv(s/'pure_no_hydrometeors.csv')
assert np.array_equal(p.profile_id,x.profile_id)
z=x[['profile_id','date','native_sign','date_weight']].copy()
for region in ['toa','surface','above','within','below']:
    y=p[region]
    z[region+'_B']=y
    z[region+'_A']=x['clear_'+region]-y
    z[region+'_C']=x['pure_'+region]-y
    z[region+'_H']=x['base_'+region]-x['clear_'+region]
    z[region+'_I']=z[region+'_H']-z[region+'_C']
    z[region+'_D11']=x['base_'+region]
    assert np.max(abs(z[region+'_D11']-z[[region+'_'+k for k in 'BACI']].sum(axis=1)))<1e-8
for k in ('B','A','C','I','H','D11'):
    res=z['toa_'+k]-z['surface_'+k]-z['within_'+k]-z['above_'+k]-z['below_'+k]
    assert abs(res).max()<1e-8
put(z,'vertical_terms')
old=pd.read_csv(s/'strict_factorial_columns.csv').set_index('profile_id').loc[z.profile_id]
maxgrid={k:abs(z['toa_'+k].values-old[k].values).max() for k in ('B','A','C','I','D11')}
print('coarser to finer maxima',maxgrid)
tot=[]
for label,g in [('Strict',z),('Cooling',z[z.native_sign<0]),('Near zero',z[z.native_sign==0]),('Warming',z[z.native_sign>0])]:
    r=resample(g.date)
    for region in ['toa','surface','above','within','below']:
        for k in ['B','A','C','I','D11','H']:
            y=g[region+'_'+k]
            low,high=ci(res_mean(g,y,r))
            tot.append(dict(group=label,n=len(g),days=g.date.nunique(),region=region,term=k,mean=mw(g,y),lo=low,hi=high,npositive=sum(y>0),nnegative=sum(y<0)))
summary=put(tot,'vertical_means')
print(summary.loc[(summary.group=='Near zero')&summary.region.isin(['within','below','above','toa'])].round(5).to_string(index=False))
rstats=[]
for name,t in [('Strict',x),('Near zero',x[x.native_sign==0]),('Cooling',x[x.native_sign<0]),('Warming',x[x.native_sign>0])]:
    t=t[t.within>.1]
    r=resample(t.date)
    v=100*t.above/t.within
    q1,med,q9=wq(v,t.date_weight)
    lo,hi=ci(res_q(t,v,r))
    rstats.append(dict(group=name,usable=len(t),p10=q1,median=med,p90=q9,lo=lo,hi=hi))
put(rstats,'paired_above')
x['pattern']=np.select([(x.below<0)&(x.net>0),(x.below<0)&(x.net<=0),(x.below>=0)&(x.net>0)],['below_loss_net_loss','below_loss_net_gain','below_gain_net_loss'],default='below_gain_net_gain')
d=x[x.pattern=='below_loss_net_gain']
assert (d.native_sign==-1).all() and len(d)==197 and (d.base_up_top>0).all()
pat=[]
for pattern,t in x.groupby('pattern'):
    m1=t.below_q975<0 if pattern.startswith('below_loss') else t.below_q025>0
    m2=t.net_q025>0 if pattern.endswith('net_loss') else t.net_q975<0
    pat.append(dict(pattern=pattern,n=len(t),days=t.date.nunique(),share=t.date_weight.sum()*100/x.date_weight.sum(),cooling=sum(t.native_sign<0),near=sum(t.native_sign==0),warming=sum(t.native_sign>0),mean_above=mw(t,t.above),mean_below=mw(t,t.below),mean_up_top=mw(t,t.base_up_top),mean_down_top=mw(t,t.base_down_top),both_intervals=sum(m1&m2),both_plus_inside=sum(m1&m2&t.mc_positive)))
put(pat,'patterns')
eta=x.filter(regex='^base_eta10_').values
press=x.filter(regex='^dp_').values
err=abs((eta*press).sum(1)*1004/86400/9.80665-x.within.values)
assert err.max()<1e-8
print('max energy residual of height remapping',err.max())
# Test whether there exists a direction with nonnegative signed margins and at least one strictly positive margin.
# Box constraints normalize the direction, which is arbitrary up to a positive multiplier.
test=[]
x['tg']=x.dominant_type.where(x.dominant_type.map(x.dominant_type.value_counts())>=30,'other')
for th in (.02,.05,.10):
    y=classify(x.D,x.D_fine,th)
    for exclude in [False,True]:
        d=x[(y!=0)&(~x.tg.eq('other') if exclude else True)]
        for adjust in [False,True]:
            if th!=.05 and (exclude or adjust):continue
            a=np.column_stack([np.ones(len(d)),(d.reflection_native-.5)/.1,pd.get_dummies(d.tg,drop_first=True,dtype=float)])
            if adjust:a=np.column_stack([a,(d.solar_zenith_deg-50)/10,np.log1p(d.cloud_tau_visible)-2])
            signs=y[d.index]
            margins=signs[:,None]*a
            fit=linprog(-margins.sum(0),A_ub=-margins,b_ub=np.zeros(len(a)),bounds=(-1.,1.),method='highs')
            assert fit.success
            test.append(dict(cutoff=th,exclude_rare=exclude,add_sza_log1p_tau=adjust,n=len(d),rank=np.linalg.matrix_rank(a),p=a.shape[1],maximum_feasible_sum=-fit.fun,separation=-fit.fun>1e-6))
print(put(test,'separation').to_string(index=False))

rows=[]
for sg,t in x.groupby('native_sign'):
    r=resample(t.date)
    for k,kname in [('D_fine','TOA'),('total_surface_loss','Surface loss'),('atm_fine','Atmospheric gain')]:
        lo,hi=ci(res_mean(t,t[k],r))
        rows.append(dict(sign=sg,metric=kname,mean=mw(t,t[k]),lo=lo,hi=hi))
put(rows,'boundary_means')
rows=[]
a=pd.read_csv(s/'asymmetry.csv')
for dg,d in a.groupby('dg'):
    rows.append(dict(delta_g=dg,n=len(d),gain=sum(d.within>0),loss_below=sum(d.below<0),net_loss=sum(d.above+d.below<0),n_near=sum(d.toa.between(-.05,.05)),example=d[d.profile_id=='20250827_07086D_3971'].toa.values[0]))
put(rows,'asymmetry_check')
sm=[]
a=pd.read_csv(s/'selection.csv')
a=a[a.native_sign==0]
for name,d in [('Full',a),('Strict',a[a.strict]),('Known',a[a.atl_support_status!='unknown']),('Both within 0.02',a[(a.D.abs()<=.02)&(a.D_fine.abs()<=.02)])]:
    sm.append(dict(group=name,n=len(d),dates=d.date.nunique(),within=qm(d,d.within),below=qm(d,d.below)))
print(put(sm,'neutral_subsets').to_string(index=False))
t=pd.read_csv(s/'strict_optical_perturbations.csv')
stats=[]
for k,d in t.groupby('state'):
    assert len(d)==2883
    y=classify(d.toa,d.toa_fine,.05)
    assert (y==d.trial_sign).all()
    stats.append(dict(state=k,n=len(d),warmer=sum((d.native_sign<0)&(y>0)),cooler=sum((d.native_sign>0)&(y<0)),warm=mw(d,y>0)*100))
print(put(stats,'optical_classes').to_string(index=False))
pop=[]
for nm,d in [('Baseline',x),('Stable',x[x.stable])]:
    for sg,grp in d.groupby('native_sign'):
        pop.append(dict(sample=nm,group=sg,n=len(grp),days=grp.date.nunique(),countshare=100*len(grp)/len(d),dweight=100*grp.date_weight.sum()/d.date_weight.sum(),median_R=qm(grp,grp.reflection_native),median_SSA=qm(grp,grp.target_ssa_visible)))
put(pop,'composition')
print('Dominant aerosol type, count, weighted share and modal SSA')
for na,d in x.groupby('dominant_type'):
    print(na,len(d),100*d.date_weight.sum()/x.date_weight.sum(),d.target_ssa_visible.round(4).mode().tolist())
print('FOR R / SSA')
for y in [.2,.4,.6]:
    d=x[x.target_ssa_visible.between(.94,.97,inclusive='left') & x.reflection_native.between(y,y+.2,inclusive='left')]
    print(y,len(d),100*mw(d,d.native_sign==1))
