from pathlib import Path
import sys,numpy as np
BASE=(Path(__file__).resolve().parents[2]/'outputs/public_model_sensitivity_20260926')
sys.path.insert(0,str(BASE/'model_v2'))
from columns import split_column
HERE=Path(__file__).resolve().parent/'source_inputs'
def load_column(profile_id):
    with np.load(HERE/'annual/com_columns/columns'/(profile_id+'.npz')) as f:
        col={k:(np.asarray(f[k],dtype=float) if f[k].dtype.kind=='f' else np.asarray(f[k])) for k in f.files}
    rain=np.zeros(len(col['height_layer_m']))
    if np.any(col['rain_water_content_kgm3']>0):
        with np.load(HERE/'rain_v2/columns'/(profile_id+'.npz')) as f:rain=f['rain_effective_radius_m'].copy()
    col['rain_effective_radius_m']=rain
    return col
