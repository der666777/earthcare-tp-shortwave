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
