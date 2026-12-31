"""Validation of the Extension 1B multi-participant comparators against genuine REML linear mixed models.

The Extension 1B comparators in simulation_extensions.py are closed-form NumPy implementations:
  * person-centred within-person fixed-effects regression (approximates the within-person slope of a
    random-intercept LMM),
  * a two-stage random-slope analysis (per-person OLS slopes, one-sample t test across persons, k-1 df),
  * the same estimators after per-person Prais-Winsten AR(1) quasi-differencing.

This script regenerates the IDENTICAL simulated cohorts (same seed and random-number call order as
simulation_extensions.main) and, on each cohort, additionally fits genuine REML linear mixed models with
statsmodels MixedLM:
  * random intercept:               y ~ x + steps + weekday, (1 | person)
  * random intercept + random slope: y ~ x + steps + weekday, (1 + x | person)
  * random intercept on 30-day causally standardized series
Inference uses the Wald z test for the fixed effect of x (statsmodels default).
AR(1) residual structures are not available in MixedLM and are therefore not re-fitted.

Usage:
    python code/lmm_reml_validation.py output
Writes output/lmm_reml_validation.json. Requires statsmodels (>=0.14).
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import simulation_extensions as se  # noqa: E402

warnings.filterwarnings('ignore')


def panel_frame(panel, use_30d_z=False):
    rows = []
    for pid, (Xraw, wd) in enumerate(panel):
        if use_30d_z:
            st = se.zscore_w(Xraw[:, 0], 30, 7)
            x = se.zscore_w(Xraw[:, 1], 30, 7)
            y = se.zscore_w(Xraw[:, 2], 30, 7)
        else:
            st, x, y = Xraw[:, 0], Xraw[:, 1], Xraw[:, 2]
        ok = ~np.isnan(x) & ~np.isnan(y) & ~np.isnan(st)
        if ok.sum() < 30:
            continue
        rows.append(pd.DataFrame(dict(pid=pid, x=x[ok], y=y[ok], st=st[ok], wd=wd[ok].astype(int))))
    return pd.concat(rows, ignore_index=True)


def reml_p(df, random_slope=False):
    re = '~x' if random_slope else '1'
    try:
        md = smf.mixedlm('y ~ x + st + C(wd)', df, groups=df['pid'], re_formula=re)
        fit = md.fit(reml=True, method=['lbfgs', 'powell'], disp=False)
        p = float(fit.pvalues['x'])
        conv = bool(getattr(fit, 'converged', True))
        return (p if np.isfinite(p) else 1.0), conv
    except Exception:
        return float('nan'), False


def replay_ext1a(rng):
    """Consume the random stream exactly as Extension 1A does (results discarded)."""
    t_idx = np.arange(730)
    for _, sc in se.SCENARIOS.items():
        conf_t = (1, 2) if sc['conf'] > 0 else ()
        for _ in range(500):
            X, wd = se.gen_person(rng, 730, 3, sc, present=0.54, conf_targets=conf_t)
            p_ws, _, _ = se.run_single_person_wearscreen(X, wd, 30, 7)
            if p_ws is None:
                continue
            se.gls_ar1_single_p(X[:, 1], X[:, 2], X[:, 0], wd)
            se.spline_gam_p(X[:, 1], X[:, 2], X[:, 0], wd, t_idx, 730, n_basis=12)


def main(outdir):
    t0 = time.perf_counter()
    rng = np.random.default_rng(se.SEED)
    replay_ext1a(rng)
    out = dict(seed=se.SEED, n_cohorts=250, k=20, days=365,
               note='Identical cohorts to simulation_extensions.json Extension 1B; REML MixedLM refits added.')
    res = {}
    for label, sname, b_true in [('S2_null', 'S2_drift_devices', 0.0),
                                 ('S3_null', 'S3_plus_confounder', 0.0),
                                 ('S2_power_rho015', 'S2_drift_devices', 0.21)]:
        sc = se.SCENARIOS[sname]
        conf_t = (1, 2) if sc['conf'] > 0 else ()
        couple = {(1, 2): b_true} if b_true > 0 else None
        keys = ['approx_ri', 'approx_rs', 'approx_ar1_ri', 'approx_ar1_rs', 'approx_30dz_ri', 'wearscreen_pool',
                'reml_ri', 'reml_rs', 'reml_30dz_ri']
        hits = {k: 0 for k in keys}
        n_ok = {k: 0 for k in keys}
        nonconv = dict(reml_ri=0, reml_rs=0, reml_30dz_ri=0)
        agree = dict(ri=0, rs=0, z=0)
        for c in range(250):
            panel = [se.gen_person(rng, 365, 3, sc, present=0.54, couple=couple, conf_targets=conf_t) for _ in range(20)]
            p_mb, p_rs, _ = se.lmm_panel_test(panel, use_ar1=False, use_30d_z=False)
            p_ar_mb, p_ar_rs, _ = se.lmm_panel_test(panel, use_ar1=True, use_30d_z=False)
            p_z_mb, _, _ = se.lmm_panel_test(panel, use_ar1=False, use_30d_z=True)
            p_ws, _ = se.wearscreen_panel_test(rng, panel, n_perm=400)
            df_raw = panel_frame(panel, False)
            df_z = panel_frame(panel, True)
            p_ri, c1 = reml_p(df_raw, False)
            p_rsl, c2 = reml_p(df_raw, True)
            p_zri, c3 = reml_p(df_z, False)
            for k, p in [('approx_ri', p_mb), ('approx_rs', p_rs), ('approx_ar1_ri', p_ar_mb),
                         ('approx_ar1_rs', p_ar_rs), ('approx_30dz_ri', p_z_mb), ('wearscreen_pool', p_ws),
                         ('reml_ri', p_ri), ('reml_rs', p_rsl), ('reml_30dz_ri', p_zri)]:
                if np.isfinite(p):
                    hits[k] += int(p < 0.05)
                    n_ok[k] += 1
            nonconv['reml_ri'] += int(not c1)
            nonconv['reml_rs'] += int(not c2)
            nonconv['reml_30dz_ri'] += int(not c3)
            agree['ri'] += int((p_mb < 0.05) == (p_ri < 0.05))
            agree['rs'] += int((p_rs < 0.05) == (p_rsl < 0.05))
            agree['z'] += int((p_z_mb < 0.05) == (p_zri < 0.05))
            if (c + 1) % 50 == 0:
                print(f'  {label}: {c + 1}/250 cohorts ({time.perf_counter() - t0:.0f} s)', flush=True)
        res[label] = {k: round(hits[k] / max(1, n_ok[k]), 4) for k in keys}
        res[label]['n_valid'] = n_ok
        res[label]['nonconverged'] = nonconv
        res[label]['decision_agreement'] = {k: round(v / 250, 4) for k, v in agree.items()}
        print(label, json.dumps(res[label]), flush=True)
    out['results'] = res
    out['elapsed_s'] = round(time.perf_counter() - t0, 1)
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, 'lmm_reml_validation.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    print('wrote', os.path.join(outdir, 'lmm_reml_validation.json'), out['elapsed_s'], 's')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'output')
