"""Safe JSON metadata I/O; no physical or statistical calculations."""
from pathlib import Path
import json,os,time,tempfile
import numpy as np

def json_safe(value):
 if isinstance(value,dict):return {str(k):json_safe(v) for k,v in value.items()}
 if isinstance(value,(list,tuple)):return [json_safe(v) for v in value]
 if isinstance(value,np.ndarray):return json_safe(value.tolist())
 if isinstance(value,np.generic):return json_safe(value.item())
 if isinstance(value,float) and not np.isfinite(value):return None
 if isinstance(value,Path):return str(value)
 return value

def _locked(error):return isinstance(error,PermissionError) or getattr(error,'winerror',None) in (5,32,33)

def read_json(path,lock_timeout=8.):
 deadline=time.monotonic()+lock_timeout
 while True:
  try:return json.loads(Path(path).read_text(encoding='utf-8'))
  except OSError as error:
   if not _locked(error) or time.monotonic()>=deadline:raise
   time.sleep(.05)

def write_json(path,value,lock_timeout=8.):
 path=Path(path);payload=json.dumps(json_safe(value),ensure_ascii=False,indent=2,allow_nan=False)
 with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,prefix=path.name+'.',suffix='.tmp',delete=False) as handle:
  temporary=Path(handle.name);handle.write(payload);handle.flush();os.fsync(handle.fileno())
 deadline=time.monotonic()+lock_timeout
 try:
  while True:
   try:os.replace(temporary,path);return
   except OSError as error:
    if not _locked(error) or time.monotonic()>=deadline:raise
    time.sleep(.05)
 finally:
  if temporary.exists():temporary.unlink()
