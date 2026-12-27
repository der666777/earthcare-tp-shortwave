"""Initialize the native RRTMG routine using its verified double-pointer ABI.

The Windows climlab-rrtmg 0.3 F2PY wrapper mis-resolves the initialization
argument kind and accepts a C float, while Driver.f90 expects real(kind_rb)
(double). F2PY's _cpointer exposes the original Fortran entry point. Do not
pass through the defective generated scalar conversion. Fluxes are unchanged;
the heat-capacity-dependent heating rates regain their correct finite scale.
"""
import ctypes
import math


def initialize_rrtmg_sw(cpdair=1004.0):
    from climlab_rrtmg import rrtmg_sw
    if not math.isfinite(cpdair) or cpdair <= 0:
        raise ValueError('cpdair must be finite and positive in J kg-1 K-1')
    get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
    get_pointer.restype = ctypes.c_void_p
    get_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    pointer = get_pointer(rrtmg_sw.climlab_rrtmg_sw_ini._cpointer, None)
    if not pointer:
        raise RuntimeError('Missing native RRTMG initialization entry point')
    initializer = ctypes.CFUNCTYPE(None, ctypes.POINTER(ctypes.c_double))(pointer)
    capacity = ctypes.c_double(cpdair)
    initializer(ctypes.byref(capacity))
    return {'method': 'f2py_native_cpointer_double', 'cpdair_J_kg_K': cpdair}
