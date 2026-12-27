"""Native newly screened TC inputs; independent SPA/ephemeris, no archived samples."""
from pathlib import Path
import sys,json,hashlib
import numpy as np,pandas as pd
BASE=(Path(__file__).resolve().parents[3]/'outputs/public_model_sensitivity_20260926')
sys.path.insert(0,str(BASE/'dependencies'))
import pvlib
from pvlib import spa,solarposition
HERE=Path(__file__).resolve().parent;OUT=HERE/'annual/solar_geometry'
def calculate(p):
 utc=pd.to_datetime(p.time,unit='s',utc=True);dt=spa.calculate_deltat(utc.dt.year.to_numpy(),utc.dt.month.to_numpy())
 return spa.solar_position(p.time.to_numpy(),p.lat.to_numpy(),p.lon.to_numpy(),p.elevation_m.to_numpy(),0.,12.,dt,0.5667,numthreads=1)[1]
def main():
 OUT.mkdir(parents=True,exist_ok=True);stamp=pd.Timestamp('2003-10-17T19:30:30Z').timestamp();check=spa.solar_position(np.array([stamp]),39.742476,-105.1786,1830.14,820.,11.,67.,0.5667,numthreads=1);ref=float(abs(check[0,0]-50.111622));assert ref<1e-5
 p=pd.read_parquet(HERE/'annual/target_screen/lineage_qualified_candidates.parquet');p['spa_sza_deg']=calculate(p)
 p[['profile_id','time','lat','lon','elevation_m','solar_zenith_screen_deg','spa_sza_deg']].to_parquet(OUT/'annual_solar_geometry.parquet',index=False)
 # Input-only monthly evenly spaced positions, never selected by flux/error.
 chosen=[]
 for _,g in p.groupby(p.frame_key.str[:6]):chosen.extend(g.sort_values('profile_id').index[np.linspace(0,len(g)-1,min(80,len(g))).astype(int)])
 q=p.loc[chosen].copy();ep=solarposition.ephemeris(pd.DatetimeIndex(pd.to_datetime(q.time,unit='s',utc=True)),q.lat.to_numpy(),q.lon.to_numpy(),pressure=0).zenith.to_numpy();q['ephemeris_sza_deg']=ep;q.to_csv(OUT/'fresh_independent_geometry_check.csv',index=False,encoding='utf-8-sig');error=float(np.max(abs(ep-q.spa_sza_deg)));assert error<.02
 summary=dict(pvlib_version=pvlib.__version__,spa_source_sha256=hashlib.sha256(Path(spa.__file__).read_bytes()).hexdigest(),reference_apparent_zenith_error_deg=ref,annual_profiles=len(p),annual_spa_range=[float(p.spa_sza_deg.min()),float(p.spa_sza_deg.max())],annual_screen_spa_max_difference_deg=float(abs(p.spa_sza_deg-p.solar_zenith_screen_deg).max()),annual_80deg_membership_changes=int(((p.spa_sza_deg<80)!=(p.solar_zenith_screen_deg<80)).sum()),independent_ephemeris_profiles=len(q),independent_ephemeris_max_difference_deg=error,public_model_solar_geometry_validated=True,solar_definition='Unrefracted topocentric NREL SPA zenith at fresh TC location/time; zero pressure; delta T pvlib estimate',old_modeled_or_flux_inputs_used=False)
 (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
