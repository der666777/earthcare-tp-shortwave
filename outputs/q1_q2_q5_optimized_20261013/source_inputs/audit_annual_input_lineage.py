"""Verify exact CAP input identifiers; cross-product baseline labels are not a join key."""
import json
from pathlib import Path
import h5py
import pandas as pd

HERE=Path(__file__).resolve().parent
OUT=HERE/'annual/target_screen'

def decode(v):
    return v.decode().strip() if isinstance(v,bytes) else str(v).strip()

def main():
    sources=pd.read_csv(HERE/'annual/annual_source_universe.csv').fillna('').set_index('frame_key')
    p=pd.read_parquet(OUT/'all_candidates.parquet')
    rows=[]
    for key in sorted(p.frame_key.unique()):
        s=sources.loc[key];r=dict(frame_key=key,input_lineage_compatible=False,reason='missing_cap')
        if Path(s.cap_path).is_file():
            with h5py.File(s.cap_path) as f:
                inputs=decode(f['HeaderData/VariableProductHeader/SpecificProductHeader/InputFileList'][()]).splitlines()
                r['cap_id']=decode(f['HeaderData/FixedProductHeader/File_Name'][()])
            with h5py.File(s.tc_path) as f:r['tc_id']=decode(f['HeaderData/FixedProductHeader/File_Name'][()])
            with h5py.File(s.ebd_local_path) as f:r['ebd_id']=decode(f['HeaderData/FixedProductHeader/File_Name'][()])
            r.update(cap_input_tc='|'.join(x for x in inputs if '_AC__TC__2B_' in x),cap_input_ebd='|'.join(x for x in inputs if '_ATL_EBD_2A_' in x))
            r['input_lineage_compatible']=r['tc_id'] in inputs and r['ebd_id'] in inputs
            r['reason']='exact_input_ids_match' if r['input_lineage_compatible'] else 'input_id_mismatch'
        rows.append(r)
    a=pd.DataFrame(rows);a.to_csv(OUT/'input_lineage_audit.csv',index=False)
    p=p.rename(columns={'preliminary_input_eligible':'legacy_same_label_eligible'}).merge(a[['frame_key','input_lineage_compatible','reason']],on='frame_key',validate='many_to_one')
    p['preliminary_input_eligible']=p.input_lineage_compatible&p.cap_match&p.cap_quality0&p.cap_positive_overlap
    p.to_parquet(OUT/'lineage_qualified_candidates.parquet',index=False)
    p['month']=p.frame_key.str[:6]
    p.groupby('month').agg(candidates=('profile_id','size'),eligible=('preliminary_input_eligible','sum'),legacy_label_eligible=('legacy_same_label_eligible','sum')).to_csv(OUT/'lineage_monthly_counts.csv')
    q=p[p.preliminary_input_eligible]
    summary=dict(candidate_profiles=len(p),eligible_profiles=len(q),eligible_frames=q.frame_key.nunique(),eligible_dates=q.date.nunique(),lineage_status=a.reason.value_counts().to_dict(),final_cohort=False,sealed_fluxes_read=False)
    (OUT/'lineage_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
