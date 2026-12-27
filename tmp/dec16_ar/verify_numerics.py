"""Verify numerical results from the archived inputs without rerunning the solver."""
from pathlib import Path
import numpy as np
import pandas as pd
import json
root=Path(__file__).resolve().parent
s=root/'data'
r=root/'results'
z=pd.read_csv(s/'profiles.csv')
d=pd.read_csv(s/'selection.csv')
a=np.load(s/'draws.npz',allow_pickle=False)
checks={}
def confirm(label,value,expected,atol=0.0):
    if isinstance(value,np.generic):
        value=value.item()
    ok=np.isclose(value,expected,rtol=0,atol=atol) if not isinstance(value,str) else value==expected
    checks[label]={'computed':value,'reference':expected,'atol':atol,'pass':bool(ok)}
    if not ok: raise ValueError((label,value,expected))
def wm(x,w,q=.5):
    # Independent implementation via ascending values and cumulative probability.
    u=pd.Series(np.asarray(w),index=np.asarray(x)).groupby(level=0,sort=True).sum()
    return float(u.index[(u.cumsum()>=u.sum()*q).to_numpy()][0])
confirm('selection',len(d),5504)
confirm('full dates',d.date.nunique(),288)
confirm('unique strict identifiers',z.profile_id.nunique(),2883)
confirm('strict dates',z.date.nunique(),253)
confirm('membership',bool(set(d[d.strict].profile_id)==set(z.profile_id)),True)
confirm('date weights',abs(d.date_weight-1/(d.date.nunique()*d.date.map(d.date.value_counts()))).max(),0,1e-13)
confirm('weights inherited',abs(z.date_weight-z.profile_id.map(d.set_index('profile_id').date_weight)).max(),0,1e-13)
confirm('flux balance',abs(z.D_fine-z.sfc_fine-z.atm_fine).max(),0,1e-8)
confirm('vertical partition',abs(z.above+z.within+z.below-z.atm_fine).max(),0,1e-8)
confirm('positive inside',(z.within>0).sum(),2883)
below=z.below<0
net=z.above+z.below<0
confirm('loss below',below.sum(),2861)
confirm('net loss outside',net.sum(),2665)
confirm('both',sum(below&net),2664)
confirm('loss below only',sum(below&~net),197)
confirm('net loss only',sum(net&~below),1)
confirm('gain above outweighs loss below, all TOA cooling',bool((z.loc[below&~net,'native_sign']==-1).all()),True)
confirm('weighted loss below',100*np.average(below,weights=z.date_weight),97.9,.05)
confirm('weighted net offset',100*np.average(net,weights=z.date_weight),87.9,.05)
confirm('eligible strict',sum(z.within>.1),2858)
near=(z.D_fine>=-.05)&(z.D_fine<.05)
confirm('near zero matches strict class',bool((near==z.native_sign.eq(0)).all()),True)
v=z[near]
confirm('near-zero profiles',len(v),82)
confirm('near-zero dates',v.date.nunique(),46)
confirm('near-zero opposed',sum((v.below<0)&(v.within>.1)),82)
confirm('near-zero net loss',sum(v.atm_fine<v.within),82)
for label,y,expected in [('below',-v.below,[6.6,14.8,31.0]),('net',-v.below-v.above,[5.5,13.4,29.3])]:
    for q,ref in zip([.1,.5,.9],expected):
        confirm(label+' q'+str(q),wm(100*y/v.within,v.date_weight,q),ref,.05)
confirm('paired upper contribution',wm(100*v.above/v.within,v.date_weight),1.55,.005)
confirm('pure below as pct of absorbing below',100*np.average(v.pure_below,weights=v.date_weight)/np.average(v.below,weights=v.date_weight),87.9,.05)
p=pd.read_csv(s/'pure_no_hydrometeors.csv').set_index('profile_id').loc[v.profile_id]
for name,values,ref in [('absorbing inside',v.within-v.clear_within,.233),('absorbing below',v.clear_below-v.below,.095),('scattering inside',v.pure_within-p.within.to_numpy(),-.002),('scattering below',p.below.to_numpy()-v.pure_below,.089)]:
    confirm('hydrometeor effect '+name,np.average(values,weights=v.date_weight),ref,.0005)
confirm('draw keys',bool(np.array_equal(a['profile_id'],z.profile_id)),True)
confirm('draw order',','.join(a['variables']),'toa,above,within,below')
confirm('draws per profile',a['delta'].shape[1],200)
toa,u,i,l=np.moveaxis(a['delta'],2,0)
neg=z.atm_fine<0
confirm('lower column absorption with an in-layer gain',sum(neg),25)
confirm('column reduction occurs on these dates',z.date[neg].nunique(),7)
confirm('column reduction percent by weight',100*np.average(neg,weights=z.date_weight),.58,.005)
confirm('column reduction, dominant type',sum(z.dominant_type[neg]=='sea_salt'),25)
confirm('column reduction, other grid',bool((neg==(z.D_atmosphere<0)).all()),True)
ql,qh=np.percentile((u+i+l)[neg],[2.5,97.5],axis=1)
confirm('column reduction intervals spanning zero',sum((ql<0)&(qh>0)),25)
confirm('net offsets above 100 percent, eligible',sum((z.within>.1)&(-(z.above+z.below)>z.within)),24)
inside=np.percentile(i,2.5,axis=1)>0
outside=np.percentile(l,97.5,axis=1)<0
atten=np.percentile(u+l,97.5,axis=1)<0
rev=np.percentile(u+l,2.5,axis=1)>0
confirm('near-zero opposing intervals',sum(near&inside&outside),82)
confirm('near-zero net interval',sum(near&atten),80)
confirm('strict opposing intervals',sum(inside&outside),2795)
confirm('reversal supported in both intervals',sum((below&~net)&rev&outside),30)
four=np.logical_or.reduce([(z.D_fine>=c-.05)&(z.D_fine<c+.05) for c in [-1,-.5,0,.5]])
confirm('four bins',sum(four),279)
confirm('four bins in-layer interval',sum(four&inside),279)
confirm('four bins opposing intervals',sum(four&inside&outside),268)
ts=np.percentile(toa,[2.5,97.5],axis=1)
confirm('four bins TOA spanning zero',sum(four&(ts[0]<=0)&(ts[1]>=0)),189)
stable=(ts[0]>.1)|(ts[1]<-.1)
confirm('stable profiles',sum(stable),1309)
confirm('stable share by weight',np.average(stable,weights=z.date_weight)*100,48.8,.005)
confirm('stable warming',np.average(z.native_sign[stable]>0,weights=z.date_weight[stable])*100,8.95,.005)
for sw,h in [('full',d),('strict',z),('known',d[d.atl_support_status!='unknown'])]:
    for th,ref in [(.05,{'strict':25.53,'full':27.08,'known':22.56}[sw])]+([(.02,27.93),(.10,24.94)] if sw=='full' else []):
        confirm('warming '+sw+' '+str(th),100*np.average(np.minimum(h.D,h.D_fine)>th,weights=h.date_weight),ref,.005)
cols=[f'base_eta10_{j:02d}' for j in range(10)]
eta=z[cols].to_numpy()
dp=z[[f'dp_{j:02d}' for j in range(10)]].to_numpy()
confirm('energy reconstruction',np.abs(np.einsum('ij,ij->i',eta,dp)*1004/(9.80665*86400)-z.within.to_numpy()).max(),0,1e-8)
peak=np.argmax(eta,axis=1)
for k,ref in [(0,24.3),(9,33.6)]:
    confirm('relative peak, index '+str(k),pd.Series(peak==k).groupby(z.date).mean().mean()*100,ref,.05)
confirm('median peak eta',wm((peak+.5)/10,1/z.date.map(z.date.value_counts())),.55)
confirm('fixed-grid peak inside',sum(z.max_in_layer),2818)
hv=np.load(s/'height.npz',allow_pickle=False)
m=pd.DataFrame(hv['delta_H'],index=z.date).groupby(level=0).mean().mean()
confirm('fixed-grid peak amplitude',m.max(),.118,.0005)
confirm('fixed-grid peak altitude',hv['height_km'][m.idxmax()],6.625)
q=pd.read_csv(s/'domains.csv')
confirm('domains',len(q),950)
confirm('all selected coverage',q.selected_along_coverage.median()*100,9.88,.005)
confirm('valid model coverage',q.valid_model_along_coverage.median()*100,9.49,.005)
u=q[q.domain_observation_high&q.upward_residual_wm2.notna()]
confirm('eligible domains',len(u),471)
confirm('paired coverages',abs(u.selected_along_coverage-u.valid_model_along_coverage).max(),0,1e-12)
confirm('rmsd all eligible domains',np.sqrt((u.upward_residual_wm2**2).groupby(u.date).mean().mean()),104.53,.005)
h=u[u.valid_model_along_coverage.between(.5,.8,inclusive="left")]
confirm('domains with 50-80 percent coverage',len(h),12)
confirm('rmsd 50-80 percent coverage',np.sqrt((h.upward_residual_wm2**2).groupby(h.date).mean().mean()),38.44,.005)
k=pd.read_csv(s/'bma_points.csv')
confirm('point comparisons',len(k),2412)
confirm('rmsd points',np.sqrt((k.upward_residual_wm2**2).groupby(k.date).mean().mean()),109.57,.005)
b=pd.read_csv(r/'bins.csv')
b=b[(b.width==.1)&b.center.isin([-1,-.5,0,.5])]
confirm('original relative position',b.raw_n.sum(),87)
confirm('after recentering',b.centered_n.sum(),94)
o=pd.read_csv(r/'odds.csv')
confirm('reference odds ratio',o[(o.cutoff==.05)&~o.rare_excluded&~o.plus_sza_cloud].OR.iloc[0],47.3,.05)
confirm('multivariable odds ratio',o[(o.cutoff==.05)&~o.rare_excluded&o.plus_sza_cloud].OR.iloc[0],365.4,.05)
variants=pd.read_csv(s/'optical_sample.csv')
confirm('nine optical variants',variants.state.nunique(),9)
confirm('profiles with all variants',int((variants.groupby('profile_id').state.nunique()==9).sum()),600)
confirm('strict profiles with all variants',variants.loc[variants.strict,'profile_id'].nunique(),231)
confirm('days in optical sample',variants.date.nunique(),286)
key=np.select([np.minimum(variants.toa,variants.toa_fine)>.05,np.maximum(variants.toa,variants.toa_fine)<-.05],[1,-1],default=0)
mat=variants.assign(value=key).pivot(index='profile_id',columns='state',values='value')
switched=(mat.min(axis=1)<0)&(mat.max(axis=1)>0)
confirm('changes between TOA classes in nine configurations',sum(switched),2)
confirm('strict profiles among switches',sum(mat[switched].index.isin(z.profile_id)),1)
confirm('switches between the two composition alternatives',sum((mat['composition0.8']<0)&(mat['composition1.2']>0)),2)
diag=pd.read_csv(s/'draw_diagnostics.csv').set_index('profile_id')
confirm('profiles with grid checks',len(diag),5504)
confirm('maximum difference between grids in perturbations',diag.max_grid_error.max(),.049,.0005)
confirm('lower TOA percentiles vs source',np.abs(diag.loc[z.profile_id,'q025'].to_numpy()-ts[0]).max(),0,1e-10)
confirm('upper TOA percentiles vs source',np.abs(diag.loc[z.profile_id,'q975'].to_numpy()-ts[1]).max(),0,1e-10)
(r/'verification.json').write_text(json.dumps(checks,indent=2,allow_nan=False),encoding='utf8')
print(len(checks),'numerical checks passed')
