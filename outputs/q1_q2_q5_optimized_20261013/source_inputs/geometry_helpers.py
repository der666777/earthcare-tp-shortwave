"""Geometry and HDF5 helpers for the ATL-AER / TC match."""
import numpy as np

def read(ds,sl=...):
 a=np.asarray(ds[sl],dtype=float)
 for k in ['_FillValue','missing_value']:
  for v in np.atleast_1d(ds.attrs.get(k,[])):
   try:a[a==float(v)]=np.nan
   except (TypeError,ValueError):pass
 for k,cmp in [('valid_min',np.less),('valid_max',np.greater)]:
  if k in ds.attrs:a[cmp(a,float(np.asarray(ds.attrs[k]).ravel()[0]))]=np.nan
 a[abs(a)>1e30]=np.nan
 return a

def nearest(t,ref):
 order=np.argsort(ref);v=ref[order];k=np.clip(np.searchsorted(v,t),0,len(v)-1);lo=np.maximum(k-1,0)
 return order[np.where(abs(v[lo]-t)<abs(v[k]-t),lo,k)]

def distance(a,b,c,d):
 a,b,c,d=map(np.radians,[a,b,c,d]);v=np.sin((c-a)/2)**2+np.cos(a)*np.cos(c)*np.sin((d-b)/2)**2
 return 12742*np.arcsin(np.sqrt(np.clip(v,0,1)))

def blocks(mask):
 ii=np.flatnonzero(mask)
 return np.split(ii,np.flatnonzero(np.diff(ii)>1)+1) if len(ii) else []

def edges(h,elev):
 mid=(h[:-1]+h[1:])/2;ed=np.r_[h[0]+(h[0]-h[1])/2,mid,h[-1]+(h[-1]-h[-2])/2]
 low=np.maximum(np.minimum(ed[:-1],ed[1:]),elev);high=np.maximum(ed[:-1],ed[1:]);return low,high
