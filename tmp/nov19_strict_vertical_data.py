from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit


WORKSPACE = Path(__file__).resolve().parents[1]
OUTPUTS = WORKSPACE / 'outputs'
DERIVED = WORKSPACE / 'tmp/nov19_strict_vertical/data'
INPUT = OUTPUTS / 'amt_expanded_integrated_20261102/source'
PARTITIONS = OUTPUTS / 'similar_net_effect_20261112/source/all_columns_with_partitions.csv'
GRID = OUTPUTS / 'review_revision_20261104/vertical_grid_checks.npz'
PROVENANCE = OUTPUTS / 'amt_latitude_height_20261103/source_provenance.csv'
DERIVED.mkdir(parents=True, exist_ok=True)
SIGNS = [-1, 0, 1]
COMPONENTS = ['B', 'A', 'C', 'I', 'D11']


def strict_input():
    universe = pd.read_csv(PARTITIONS)
    assert len(universe) == 5504 and universe.profile_id.is_unique
    master = pd.read_csv(INPUT / 'analysis_master.csv', usecols=['profile_id', 'strict', 'date_weight'])
    master = master.set_index('profile_id').loc[universe.profile_id]
    assert np.array_equal(master.strict, universe.strict)
    assert np.allclose(master.date_weight, universe.date_weight, rtol=0, atol=1e-14)
    strict = universe.loc[universe.strict].copy()
    assert len(strict) == 2883 and strict.date.nunique() == 253
    assert strict.geometry.eq('target_entirely_above_hydrometeors').all()
    assert strict.atl_support_status.eq('supported').all()
    assert strict.native_sign.value_counts().to_dict() == {-1: 1914, 1: 887, 0: 82}
    assert np.isfinite(strict[['above', 'within', 'below']]).all().all()
    assert np.allclose(strict[['above', 'within', 'below']].sum(axis=1), strict.atm_fine, rtol=0, atol=1e-8)
    assert np.allclose(strict.atm_fine + strict.sfc_fine, strict.D_fine, rtol=0, atol=1e-8)
    return strict


def weighted_percentiles(values, weights, probabilities):
    order = np.argsort(values, kind='stable')
    cumulative = np.cumsum(weights[order])
    return values[order][np.searchsorted(cumulative, probabilities * cumulative[-1])]


def theoretical_reflectance(ssa, beta):
    a = beta * ssa
    b = 2 * (1 - ssa)
    return 2 * a / (2 * a + b + np.sqrt(b**2 + 4 * a * b))


def diagnose(strict):
    strict.to_csv(DERIVED / 'strict_columns.csv', index=False,
                  columns=['profile_id', 'date', 'native_sign', 'date_weight', 'D', 'D_surface', 'D_atmosphere',
                           'D_fine', 'sfc_fine', 'atm_fine', 'above', 'within', 'below', 'target_ssa_visible',
                           'reflection_native', 'target_bottom_m', 'target_top_m', 'target_tau_visible'])
    days = pd.Index(strict.date.unique())
    rng = np.random.default_rng(20261119)
    resampling = rng.multinomial(len(days), np.full(len(days), 1 / len(days)), size=2000)
    vars = ['D_fine', 'loss_use', 'atm_fine', 'above', 'within', 'below']
    records = []
    for width in [.05, .10, .20]:
        bins = np.floor((strict.D_fine + width / 2) / width).astype(int)
        if width == .10:
            base_bins = bins
        for group, selected in strict.groupby(bins):
            if len(selected) < 30 or selected.date.nunique() < 10:
                continue
            weights = selected.date_weight.to_numpy()
            row = {'width': width, 'center': group * width, 'n': len(selected),
                   'days': selected.date.nunique(), 'weight': float(weights.sum() / strict.date_weight.sum())}
            boot = resampling[:, days.get_indexer(selected.date)] * weights if width == .10 else None
            for var in vars:
                values = selected[var].to_numpy()
                q = weighted_percentiles(values, weights, np.array([.1, .25, .5, .75, .9]))
                row.update({f'{var}_{key}': value for key, value in zip(['p10','p25','median','p75','p90'], q)})
                row[f'{var}_spread'] = q[-1] - q[0]
                if boot is not None:
                    order = np.argsort(values, kind='stable')
                    cumulative = np.cumsum(boot[:, order], axis=1)
                    support = cumulative[:, -1] > 0
                    cumulative = cumulative[support]
                    boot_q = [values[order][np.argmax(cumulative >= cumulative[:, -1, None] * prob, axis=1)]
                              for prob in [.1, .9]]
                    row[f'{var}_spread_lo'], row[f'{var}_spread_hi'] = np.quantile(boot_q[1] - boot_q[0], [.025, .975])
            records.append(row)
    bins = pd.DataFrame(records)
    bins.to_csv(DERIVED / 'strict_conditional_quantiles.csv', index=False)
    groups = bins[bins.width.eq(.1)]
    assert len(groups) == 32 and groups.n.sum() == 2039
    summaries = bins.groupby('width').agg(groups=('n','size'), n=('n','sum'), weight=('weight','sum'),
              min_spread=('atm_fine_spread','min'), max_spread=('atm_fine_spread','max')).reset_index()
    summaries.to_csv(DERIVED / 'strict_bin_width_summary.csv', index=False)

    zero = strict.loc[base_bins.eq(0)].sort_values('profile_id')
    weights = zero.date_weight.to_numpy()
    q25, median, q75 = weighted_percentiles(zero.atm_fine.to_numpy(), weights, np.array([.25, .5, .75]))
    candidates = []
    for low in zero.loc[zero.atm_fine.le(median)].itertuples():
        for high in zero.loc[zero.atm_fine.gt(median)].itertuples():
            gap = abs(low.D_fine - high.D_fine)
            if gap <= .005:
                candidates.append((abs(low.atm_fine-q25) + abs(high.atm_fine-q75), gap,
                                   low.profile_id, high.profile_id))
    assert candidates
    score, gap, low_id, high_id = min(candidates)
    pair_columns = ['profile_id','date','strict','geometry','atl_support_status','target_bottom_m','target_top_m',
                    'target_tau_visible','target_ssa_visible','reflection_native','cloud_tau_visible',
                    'solar_zenith_deg','surface_albedo_mean4','D_fine','sfc_fine','atm_fine','above','within','below']
    pair = strict.set_index('profile_id').loc[[low_id, high_id]].reset_index()[pair_columns]
    pair.to_csv(DERIVED / 'strict_representative_pair.csv', index=False)

    g = strict[strict.native_sign.ne(0)]
    v = ((g.target_ssa_visible - .94) / .03).to_numpy()
    matrix = np.column_stack([np.ones(len(g)), g.reflection_native.to_numpy(), v, v**2])
    target = g.native_sign.eq(1).to_numpy()
    weights = g.date_weight.to_numpy(); weights /= weights.sum()

    def loss(coef):
        score = matrix @ coef
        return np.sum(weights * (np.logaddexp(0, score) - target * score)), matrix.T @ (weights * (expit(score)-target))

    fit = minimize(loss, np.zeros(4), jac=True, method='BFGS', options={'gtol':1e-10, 'maxiter':2000})
    assert max(abs(fit.jac)) < 1e-7 and fit.x[1] > 0
    ssa = np.linspace(strict.target_ssa_visible.min(), strict.target_ssa_visible.max(), 400)
    v = (ssa-.94)/.03
    boundary = -(fit.x[0] + fit.x[2]*v + fit.x[3]*v**2) / fit.x[1]
    curves = pd.DataFrame({'ssa': ssa, 'fitted_R': boundary})
    agreement = {}
    for beta in [.1, .2, .3]:
        curves[f'R_beta{beta:.1f}'] = theoretical_reflectance(ssa, beta)
        pred = g.reflection_native.to_numpy() > theoretical_reflectance(g.target_ssa_visible.to_numpy(), beta)
        agreement[f'{beta:.1f}'] = float(np.average(pred == target, weights=weights))
    curves.to_csv(DERIVED / 'strict_threshold_curves.csv', index=False)

    original = pd.read_csv(INPUT / '逐柱四状态分解.csv').set_index('profile_id').loc[strict.profile_id].reset_index()
    assert np.array_equal(original.native_sign, strict.native_sign)
    assert np.allclose(original.D11, strict.D, rtol=0, atol=1e-8)
    assert np.allclose(original.B + original.A + original.C + original.I, original.D11, rtol=0, atol=1e-8)
    original.to_csv(DERIVED / 'strict_factorial_columns.csv', index=False,
                    columns=['profile_id','date','native_sign','date_weight',*COMPONENTS])
    decomposition = [{
        'sign': sign, 'n':len(part), **{var: np.average(part[var], weights=part.date_weight) for var in COMPONENTS}
    } for sign, part in original.groupby('native_sign')]
    pd.DataFrame(decomposition).to_csv(DERIVED / 'strict_decomposition_means.csv', index=False)

    joint = {}
    compar = []
    for sign in SIGNS:
        g = strict.loc[strict.native_sign.eq(sign)]
        w = g.date_weight.to_numpy()
        joint[str(sign)] = float(np.average((g.D_surface < 0) & (g.D_atmosphere > 0), weights=w))
        idx = days.get_indexer(g.date)
        den = resampling @ np.bincount(idx, weights=w, minlength=len(days))
        for metric, series in [('TOA',g.D), ('Surface loss',-g.D_surface), ('Atmospheric gain',g.D_atmosphere)]:
            values = series.to_numpy()
            num = resampling @ np.bincount(idx, weights=w*values, minlength=len(days))
            lo, hi = np.quantile(num[den>0]/den[den>0], [.025,.975])
            compar.append({'sign':sign,'metric':metric,'mean':np.average(values,weights=w),'lo':lo,'hi':hi})
    pd.DataFrame(compar).to_csv(DERIVED / 'strict_boundary_means.csv', index=False)

    summary = {
        'counts':{'n':len(strict),'days':strict.date.nunique(),'thermal_classes':strict.native_sign.value_counts().to_dict()},
        'bin01': summaries.loc[summaries.width.eq(.1)].iloc[0].to_dict(),
        'centers': groups[['center','n','days']].to_dict('records'),
        'zero_bin': groups.loc[groups.center.eq(0)].iloc[0].to_dict(),
        'representative_pair': pair.to_dict('records'),
        'pair_selection':{'q25':q25,'q75':q75,'eligible':len(candidates),'score':score,'toa_gap':gap},
        'theory':{'sample':2801,'beta_agreement_with_simulation':agreement,'coefficients':fit.x.tolist()},
        'decomposition':decomposition, 'joint_surface_loss_atmosphere_gain':joint,
    }
    (DERIVED / 'strict_diagnostics.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print('diagnostics', summaries.to_string(index=False), '\nrepresentative pair', pair.to_string(index=False))


def vertical(strict):
    edges = np.arange(2,16.001,.25)
    centers = (edges[:-1]+edges[1:])/2
    grid = np.load(GRID)
    index = pd.Index(grid['profile_id']).get_indexer(strict.profile_id)
    assert (index>=0).all() and np.array_equal(centers,grid['z'])
    trace = pd.read_csv(PROVENANCE).set_index('profile_id').loc[strict.profile_id]
    values = np.full((len(strict), 6, len(centers)), np.nan)
    toa_error = []
    for i, row in enumerate(trace.itertuples()):
        file = Path(row.source_npz).with_name(row.Index + '_fine.npz')
        with np.load(file) as profile:
            z = profile['height_level_m'][::-1]/1000
            p = profile['pressure_level_pa'][::-1]
            assert (np.diff(z)>0).all()
            present = (edges[:-1]>=z[0]) & (edges[1:]<=z[-1])
            dp = -np.diff(np.interp(edges,z,p))
            for j, key in enumerate([row.flux_on,row.flux_off]):
                net = profile[f'{key}_down'][::-1] - profile[f'{key}_up'][::-1]
                ix = np.clip(np.searchsorted(z,edges,side='right')-1,0,len(z)-2)
                offset = edges-z[ix]
                integral = np.r_[0,np.cumsum((net[:-1]+net[1:])*.5*np.diff(z))]
                integral = integral[ix] + net[ix]*offset + .5*np.diff(net)[ix]/np.diff(z)[ix]*offset**2
                flux = np.diff(integral)/.25
                with np.errstate(divide='ignore', invalid='ignore'):
                    heat = 9.80665*86400/1004*np.diff(np.interp(edges,z,net))/dp
                values[i,j,present] = flux[present]
                values[i,2+j,present] = heat[present]
                if j==0:
                    toa = net[-1]
                else:
                    toa_error.append(abs(toa - net[-1] - strict.D_fine.iloc[i]))
        if (i+1)%1000==0:
            print('refined profiles',i+1,flush=True)
    values[:,4] = values[:,0]-values[:,1]
    values[:,5] = values[:,2]-values[:,3]
    assert max(toa_error)<1e-8
    cached_heat = grid['coarse'][index]
    assert np.array_equal(np.isfinite(values[:,5]),np.isfinite(cached_heat))
    raw_difference = values[:,5] - cached_heat
    print('heating-cache differences',np.nanmax(abs(raw_difference)),np.sqrt(np.nanmean(raw_difference**2)),flush=True)
    np.savez_compressed(DERIVED/'strict_refined_cache.npz',values=values,profile_id=strict.profile_id.to_numpy(dtype=str))
    # The cached 0.25 km product can use a different stored pressure approximation.
    # Both diagnostics must agree at the reported precision of the mean profile.
    assert np.nanmax(np.abs(np.nanmean(raw_difference, axis=0)))<5e-4
    dates = pd.date_range('2024-12-01','2025-11-30')
    iday = dates.get_indexer(pd.to_datetime(strict.date.astype(str),format='%Y%m%d'))
    assert (iday>=0).all()
    week_of_day = np.arange(len(dates))//7
    weeks = len(np.unique(week_of_day))
    boot = np.random.default_rng(20261119).multinomial(weeks,np.full(weeks,1/weeks),size=5000)

    def stats(selected, axis):
        records=[]
        day = iday[selected]
        for j,(height,sub) in enumerate(zip(centers,axis[selected].T)):
            finite=np.isfinite(sub)
            count=np.bincount(day[finite],minlength=len(dates))
            total=np.bincount(day[finite],weights=sub[finite],minlength=len(dates))
            valid=count>0
            ratio=total[valid]/count[valid]
            sufficient=finite.sum()>=30 and valid.sum()>=10
            low=high=mean=np.nan
            if sufficient:
                avg_by_week=np.bincount(week_of_day[valid],weights=ratio,minlength=weeks)
                days_by_week=np.bincount(week_of_day[valid],minlength=weeks)
                den=boot@days_by_week
                mean=ratio.mean()
                low,high=np.quantile((boot@avg_by_week)[den>0]/den[den>0],[.025,.975])
            records.append({'height_km':height,'n':int(finite.sum()),'days':int(valid.sum()),'mean':mean,'lo':low,'hi':high})
        return pd.DataFrame(records)

    samples=[]
    variables=['net_on','net_off','heat_on','heat_off','delta_net','delta_heat']
    fixed=np.isfinite(values[:,5,(centers>5)&(centers<10)]).all(axis=1)
    for j,var in enumerate(variables):
        samples.append(stats(np.ones(len(strict),bool),values[:,j]).assign(variable=var))
    samples.append(stats(fixed,values[:,5]).assign(variable='fixed_delta_heat'))
    results=pd.concat(samples,ignore_index=True)
    results.to_csv(DERIVED / 'strict_vertical_profiles.csv',index=False)
    selected=results[(results.variable.eq('delta_heat')) & results.height_km.between(3,14)]
    peak=selected.loc[selected['mean'].idxmax()].to_dict();h=peak['height_km']
    summary={'n':len(strict),'dates':strict.date.nunique(),'fixed_n':int(fixed.sum()),
             'fixed_days':strict.loc[fixed,'date'].nunique(),'heat_peak':peak,
             'flux_at_peak':results.loc[results.variable.eq('delta_net') & results.height_km.eq(h)].iloc[0].to_dict(),
             'max_toa_match_error':max(toa_error)}
    (DERIVED/'strict_vertical_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('vertical',summary)


if __name__=='__main__':
    {'diagnostics':diagnose,'vertical':vertical}[sys.argv[1]](strict_input())
