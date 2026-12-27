"""Comparisons made on the same 82 baseline near-zero profiles."""
from common import *
x=pd.read_csv(out/'summary.csv')
b=x[x.native_sign==0]
r=resample(b.date)
rows=[]
for scenario in ['half','base','double','weak','strong']:
    d=b[scenario+'_within'];l=b[scenario+'_below'];u=b[scenario+'_above']
    assert (d>.1).all()
    for key,y in [('fraction',-100*l/d),('netfrac',-100*(l+u)/d),('within',d),('below',l)]:
        boot=res_q(b,y,r);orig=res_q(b,b[key],r)
        lo,hi=ci(boot);dlo,dhi=ci(boot-orig)
        rows.append(dict(scenario=scenario,metric=key,median=qm(b,y),lo=lo,hi=hi,diff=qm(b,y)-qm(b,b[key]),dlo=dlo,dhi=dhi))
put(rows,'paired')
def joint(a):
    return ((a.lo>0)|(a.hi<0))
z=x[x.loss_only]
print('197',z.above.min(),z.above.max(),(z.base_up_top>0).sum(),(z.base_up_top-z.base_down_top>0).sum())
print('loss only stable', (z.mc_negative & (z.net_q975<0)).sum())
print('weighted shift',np.average(z.above,weights=z.date_weight),np.average(z.below,weights=z.date_weight))
print('ratio drift median',np.quantile(b.below - b.pure_below,[0,.5,1]))
print('close groups MC',b.toa_q025.max(),b.toa_q975.min())
print('fixed grid',x.grid_flip.sum(),x.grid_bflip.sum(),x.grid_iflip.sum())
print('bin q',pd.read_csv(out/'bins.csv').groupby('width').agg({'n':['sum','size'],'within':['min','max'],'atm_fine':['min','max']}))
print('profile23',b[b.profile_id.str.endswith(('3648','4393'))][['toa_q025','toa_q975','within_q025','within_q975','below_q025','below_q975']].to_string(index=False))
print('D min', x[x.native_sign==0].D_fine.abs().max())
print('sample',np.unique(x.base_factor,return_counts=True))