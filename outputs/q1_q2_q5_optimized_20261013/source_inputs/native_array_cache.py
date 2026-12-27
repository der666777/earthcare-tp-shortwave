"""Lazy per-frame native HDF dataset cache; values/dtypes are unchanged."""
import numpy as np
class NativeArrayCache:
 def __init__(self,group):self.group=group;self.values={};self.bytes=0
 def __getitem__(self,name):
  if name not in self.values:
   value=np.asarray(self.group[name][...]);self.values[name]=value;self.bytes+=value.nbytes
  return self.values[name]

class NativeDatasetView:
 def __init__(self,dataset):self.values=np.asarray(dataset[...]);self.attrs=dict(dataset.attrs.items())
 def __getitem__(self,sl):return np.asarray(self.values[sl]).copy()

class NativeDatasetCache:
 """Attribute-preserving EBD cache; writable read() slices remain isolated."""
 def __init__(self,group):self.group=group;self.values={};self.bytes=0
 def __getitem__(self,name):
  if name not in self.values:
   value=NativeDatasetView(self.group[name]);self.values[name]=value;self.bytes+=value.values.nbytes
  return self.values[name]
