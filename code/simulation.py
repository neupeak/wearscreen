"""Simulation study: false-positive control and power of the within-person screen.

Usage: python simulation.py <raw.pkl> <outdir> [--quick]

Writes <outdir>/simulation.json and <outdir>/simdata.pkl (arrays for the figure script).
Every number quoted in the simulation section comes from simulation.json.  Seed is fixed.

Five experiments:
  A. Type I error of single tests, by method, under four nuisance scenarios.
  B. The full 19-metric screen under a global null: false "findings" per simulated person.
  C. Power of one preregistered-style test (H3) by recording length and true correlation.
  D. Power of the pooled random-effects test (H3) by number of participants.
  E. Semi-synthetic null: real resting HR against phase-randomized surrogates of real ambient noise.

Generator (one person, one metric), parameters calibrated to the discovery data (see CALIB):
  x_t = slow_t + weekday_t + fast_t, observed on a wear mask
  slow_t   = own smoothed random walk + loading * shared season + jumps at shared device changes
  fast_t   = AR(1), optionally coupled to another metric's fast part (true day-level association)
  The estimand is the day-level coupling; shared season and device jumps are nuisance by design.
"""
import sys, json, pickle, math, itertools, collections
from datetime import date, datetime, timedelta
import numpy as np
from scipy.stats import rankdata, pearsonr, spearmanr, norm, t as tdist
from scipy.signal import lfilter

import warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)
SEED = 20261019
rng = np.random.default_rng(SEED)
QUICK = '--quick' in sys.argv
REPS = 0.2 if QUICK else 1.0          # scale every replicate count
R, FIG = {}, {}

# Measured on the discovery data (2019-01-01 .. 2026-06-18) for hrv, rhr, walkHR, exercise, steps, env:
#   share of days present 0.48-0.72; variance share of the 30-day running mean ("slow") 0.11-0.34;
#   lag-1 autocorrelation of the residual after removing it -0.03-0.17; weekday SD / residual SD 0.05-0.43.
CALIB = dict(present=(0.48, 0.72), slow_share=(0.11, 0.34), fast_ac1=(-0.03, 0.17), weekday_ratio=(0.05, 0.43))

SCENARIOS = {
    'S0_white':          dict(slow=0.0, phi=0.0, wd=0.0, shared=False, conf=0.0),
    'S1_autocorrelated': dict(slow=0.0, phi=0.5, wd=0.0, shared=False, conf=0.0),
    'S2_drift_devices':  dict(slow=0.35, phi=0.2, wd=0.2, shared=True, conf=0.0),
    'S3_plus_confounder': dict(slow=0.35, phi=0.2, wd=0.2, shared=True, conf=0.4),
}
TYPICAL = SCENARIOS['S2_drift_devices']
# 'typical' reproduces the discovery data's joint presence (~0.53 of calendar days usable for noise -> resting HR);
# 'good' is a participant who wears the Watch nearly every day.
WEAR = dict(typical=0.54, good=0.90)


# ------------------------------------------------------------------ helpers shared with analysis.py
def resid(y, X):
    X = np.column_stack([np.ones(len(y)), X]); beta, *_ = np.linalg.lstsq(X, y, rcond=None); return y - X @ beta


def partial_rank(x, y, C):
    ex, ey = resid(rankdata(x), C), resid(rankdata(y), C)
    return float(np.corrcoef(ex, ey)[0, 1]), ex, ey


def shift_p(ex, ey, min_shift=30):
    """Circular-shift p over every shift in [min_shift, n - min_shift], computed exactly by FFT.
    analysis.py draws 1000 shifts at random from the same range; the exhaustive version is its limit."""
    n = len(ex); r = float(np.corrcoef(ex, ey)[0, 1])
    cc = np.fft.irfft(np.conj(np.fft.rfft(ex)) * np.fft.rfft(ey), n) / (np.linalg.norm(ex) * np.linalg.norm(ey))
    null = cc[min_shift:n - min_shift + 1]
    return (int(np.sum(np.abs(null) >= abs(r) - 1e-12)) + 1) / (len(null) + 1)


def zscore(x):
    """Within-person z against the prior 30 days (>= 7 present, sd > 0); vectorized form of analysis.py."""
    v = np.nan_to_num(x); c = (~np.isnan(x)).astype(float)
    cs = np.concatenate([[0], np.cumsum(v)]); cq = np.concatenate([[0], np.cumsum(v * v)]); cc = np.concatenate([[0], np.cumsum(c)])
    i = np.arange(len(x)); lo = np.maximum(0, i - 30)
    n = cc[i] - cc[lo]; s = cs[i] - cs[lo]; q = cq[i] - cq[lo]
    with np.errstate(all='ignore'):
        m = s / n; sd = np.sqrt(np.maximum(q / n - m * m, 0))
        z = (x - m) / sd
    z[(n < 7) | ~(sd > 1e-9) | np.isnan(x)] = np.nan
    return z


def random_effects(est, se):
    est, se = np.asarray(est, float), np.asarray(se, float); k = len(est)
    w = 1 / se ** 2; fe = np.sum(w * est) / np.sum(w)
    q = float(np.sum(w * (est - fe) ** 2)); c = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    tau2 = max(0.0, (q - (k - 1)) / c) if k > 1 and c > 0 else 0.0
    ws = 1 / (se ** 2 + tau2); return float(np.sum(ws * est) / np.sum(ws)), float(math.sqrt(1 / np.sum(ws)))


def bh(p, q=0.05):
    p = np.asarray(p); m = len(p); order = np.argsort(p); passed = np.zeros(m, bool)
    kmax = max([k for k in range(m) if p[order[k]] <= (k + 1) / m * q], default=-1)
    passed[order[:kmax + 1]] = True; return passed


# ------------------------------------------------------------------ generator
def ar1(n, phi):
    burn = 50; x = lfilter([1.0], [1.0, -phi], rng.standard_normal(n + burn))[burn:]
    return x / x.std()


def smooth_walk(n):
    w = np.cumsum(rng.standard_normal(n)); k = np.ones(60) / 60
    s = np.convolve(np.pad(w, 30, mode='edge'), k, mode='same')[30:30 + n]
    return (s - s.mean()) / (s.std() + 1e-12)


def person(n, n_metrics, sc, present=0.62, couple=None, conf_targets=()):
    """Simulate one person. Returns raw (n, n_metrics) with NaN for missing days and weekday array.
    Metric 0 is 'steps'.  couple = {(i, j): b}: fast_j <- b*fast_i + sqrt(1-b^2)*fast_j.
    conf_targets: metrics whose fast part also loads sc['conf'] on steps' fast part."""
    t = np.arange(n); wd = (t + int(rng.integers(7))) % 7
    season = np.sin(2 * np.pi * t / 365.25 + rng.uniform(0, 2 * np.pi))
    k_dev = max(1, rng.poisson(n / 1100)) if sc['shared'] else 0
    dev_at = np.sort(rng.integers(0, n, k_dev))
    fast = np.stack([ar1(n, sc['phi']) for _ in range(n_metrics)], 1)
    for j in conf_targets:
        fast[:, j] = sc['conf'] * fast[:, 0] + math.sqrt(1 - sc['conf'] ** 2) * fast[:, j]
    for (i, j), b in (couple or {}).items():
        fast[:, j] = b * fast[:, i] + math.sqrt(1 - b * b) * fast[:, j]
    X = np.empty((n, n_metrics))
    for j in range(n_metrics):
        slow = smooth_walk(n)
        if sc['shared']:
            slow = slow + rng.normal(0, 1) * season
            for a in dev_at: slow[a:] += rng.normal(0, 1.0)
            slow = (slow - slow.mean()) / (slow.std() + 1e-12)
        wdeff = rng.normal(0, 1, 7); wdeff = (wdeff - wdeff.mean()) / (wdeff.std() + 1e-12)
        fs = 1 - sc['slow'] - sc['wd'] ** 2
        X[:, j] = math.sqrt(sc['slow']) * slow + sc['wd'] * wdeff[wd] + math.sqrt(max(fs, 0.05)) * fast[:, j]
    # Missingness is mostly shared (watch not worn), as in the discovery data where single metrics are
    # present on 0.48-0.72 of days but noise, resting HR, steps and exercise are jointly present on 0.53.
    # Shared mask: random days plus multi-day gaps; then a small per-metric loss.
    wear = rng.random(n) < present / 0.88
    for _ in range(rng.poisson(n / 180)):
        a = int(rng.integers(n)); wear[a:a + int(rng.integers(3, 15))] = False
    for j in range(n_metrics):
        X[~(wear & (rng.random(n) < 0.97)), j] = np.nan
    return X, wd, dev_at


def wd_dummies(wd):
    return np.stack([(wd == k).astype(float) for k in range(6)], 1)


# ------------------------------------------------------------------ the methods compared in A
def methods_pair(X, wd, dev_at=(), ix=1, iy=2, isteps=0):
    Z = np.stack([zscore(X[:, j]) for j in range(X.shape[1])], 1)
    out = {}
    m = ~np.isnan(X[:, ix]) & ~np.isnan(X[:, iy])
    out['naive_pearson_raw'] = pearsonr(X[m, ix], X[m, iy])[1]
    m = ~np.isnan(Z[:, ix]) & ~np.isnan(Z[:, iy])
    out['z_spearman_parametric'] = spearmanr(Z[m, ix], Z[m, iy])[1]
    m &= ~np.isnan(Z[:, isteps])
    C = np.column_stack([wd_dummies(wd)[m], Z[m, isteps]])
    r, ex, ey = partial_rank(Z[m, ix], Z[m, iy], C)
    n, k = int(m.sum()), C.shape[1]
    tt = r * math.sqrt((n - 2 - k) / (1 - r * r)); out['z_partial_parametric'] = 2 * tdist.sf(abs(tt), n - 2 - k)
    out['z_partial_shift (ours)'] = shift_p(ex, ey)
    # ours, skipping the 30 days after each device change (the hardware identifier is in every HealthKit sample)
    keep = np.ones(len(wd), bool)
    for a in dev_at: keep[a:a + 30] = False
    mk = m & keep
    _, exk, eyk = partial_rank(Z[mk, ix], Z[mk, iy], np.column_stack([wd_dummies(wd)[mk], Z[mk, isteps]]))
    out['ours_skip_device_change'] = shift_p(exk, eyk)
    # raw (no z) with the same partial + shift: isolates what the z-score contributes
    m2 = ~np.isnan(X[:, ix]) & ~np.isnan(X[:, iy]) & ~np.isnan(X[:, isteps])
    _, ex2, ey2 = partial_rank(X[m2, ix], X[m2, iy], np.column_stack([wd_dummies(wd)[m2], X[m2, isteps]]))
    out['raw_partial_shift'] = shift_p(ex2, ey2)
    return out, n


def exp_A():
    reps = int(1000 * REPS); res = {}
    for name, sc in SCENARIOS.items():
        P = collections.defaultdict(list); ns = []
        for _ in range(reps):
            X, wd, dev = person(730, 3, sc, conf_targets=(1, 2))
            p, n = methods_pair(X, wd, dev); ns.append(n)
            for k, v in p.items(): P[k].append(v)
        res[name] = dict(n_days_median=float(np.median(ns)), reps=reps,
                         fpr={k: float(np.mean(np.array(v) < 0.05)) for k, v in P.items()})
        print('A', name, res[name], flush=True)
    R['A_type1'] = res


# ------------------------------------------------------------------ B: the full screen under a global null
def screen(X, wd, min_overlap=300, steps_col=0):
    nm = X.shape[1]; Z = np.stack([zscore(X[:, j]) for j in range(nm)], 1); WD = wd_dummies(wd); n = len(wd)
    tests = []
    for a, b in itertools.permutations(range(nm), 2):
        for lag in (0, 1):
            if lag == 0 and a > b: continue
            xa = Z[:n - lag, a]; yb = Z[lag:, b]; ctrl = [WD[lag:]]
            if steps_col not in (a, b): ctrl.append(Z[lag:, steps_col:steps_col + 1])
            if lag: ctrl.append(Z[:n - 1, b:b + 1])
            C = np.column_stack(ctrl); ok = ~np.isnan(xa) & ~np.isnan(yb) & ~np.isnan(C).any(1)
            if ok.sum() < min_overlap: continue
            r, ex, ey = partial_rank(xa[ok], yb[ok], C[ok]); h = len(ex) // 2
            r1 = float(np.corrcoef(ex[:h], ey[:h])[0, 1]); r2 = float(np.corrcoef(ex[h:], ey[h:])[0, 1])
            xr = X[:n - lag, a]; yr = X[lag:, b]; okr = ~np.isnan(xr) & ~np.isnan(yr)
            tests.append(dict(rho=r, p=shift_p(ex, ey), r1=r1, r2=r2, p_naive=spearmanr(xr[okr], yr[okr])[1]))
    p = np.array([t['p'] for t in tests]); fdr = bh(p)
    stable = np.array([f and abs(t['rho']) >= 0.10 and np.sign(t['r1']) == np.sign(t['r2']) and min(abs(t['r1']), abs(t['r2'])) >= 0.05
                       for t, f in zip(tests, fdr)])
    pn = np.array([t['p_naive'] for t in tests])
    return dict(m=len(tests), naive_p05=int(np.sum(pn < 0.05)), naive_bh=int(bh(pn).sum()),
                shift_p05=int(np.sum(p < 0.05)), fdr=int(fdr.sum()), stable=int(stable.sum()))


def exp_B():
    reps = int(200 * REPS); out = collections.defaultdict(list)
    for _ in range(reps):
        X, wd, dev = person(2726, 19, SCENARIOS['S2_drift_devices'])
        s = screen(X, wd)
        for k, v in s.items(): out[k].append(v)
    R['B_screen_null'] = dict(reps=reps, n_days=2726, n_metrics=19, scenario='S2_drift_devices (every test is a true null)',
                              mean={k: float(np.mean(v)) for k, v in out.items()},
                              share_persons_any_stable=float(np.mean(np.array(out['stable']) > 0)),
                              share_persons_any_fdr=float(np.mean(np.array(out['fdr']) > 0)))
    FIG['B'] = dict(out)
    print('B', R['B_screen_null'], flush=True)


# ------------------------------------------------------------------ calibration of coupling b -> population rho of our estimator
def our_rho(X, wd, ix=1, iy=2, isteps=0, min_shift=30, with_p=False):
    Z = np.stack([zscore(X[:, j]) for j in range(X.shape[1])], 1)
    m = ~np.isnan(Z[:, ix]) & ~np.isnan(Z[:, iy]) & ~np.isnan(Z[:, isteps])
    C = np.column_stack([wd_dummies(wd)[m], Z[m, isteps]])
    r, ex, ey = partial_rank(Z[m, ix], Z[m, iy], C)
    if not with_p: return r, int(m.sum())
    h = len(ex) // 2
    r1 = float(np.corrcoef(ex[:h], ey[:h])[0, 1]); r2 = float(np.corrcoef(ex[h:], ey[h:])[0, 1])
    return r, int(m.sum()), shift_p(ex, ey, min(min_shift, len(ex) // 6)), r1, r2


def calibrate(sc, present):
    bs = np.linspace(0, 0.7, 15); rhos = []
    for b in bs:
        rr = [our_rho(*person(20000, 3, sc, present=present, couple={(1, 2): b}, conf_targets=(1, 2))[:2])[0] for _ in range(2)]
        rhos.append(float(np.mean(rr)))
    return bs, np.array(rhos)


def b_for(rho, cal):
    bs, rhos = cal; return float(np.interp(rho, rhos, bs))


# ------------------------------------------------------------------ C: power by recording length
LENGTHS = [90, 120, 180, 270, 365, 545, 730, 1095]
RHOS = [0.10, 0.15, 0.20, 0.25, 0.30]


def exp_C(cal, present, tag):
    reps = int(400 * REPS); res = {}
    for L in LENGTHS:
        row = {}; elig = []
        for rho in [0.0] + RHOS:
            b = b_for(rho, cal); det = det_screen = 0
            for _ in range(reps):
                X, wd, dev = person(L, 3, TYPICAL, present=present, couple={(1, 2): b}, conf_targets=(1, 2))
                r, n, p, r1, r2 = our_rho(X, wd, with_p=True); elig.append(n)
                det += p < 0.05
                det_screen += (p < 0.005) and abs(r) >= 0.10 and np.sign(r1) == np.sign(r2) and min(abs(r1), abs(r2)) >= 0.05
            row[f'{rho:.2f}'] = dict(power_single=det / reps, power_screen=det_screen / reps)
        res[str(L)] = dict(eligible_days_median=float(np.median(elig)), by_rho=row)
        print('C', tag, L, res[str(L)], flush=True)
    R[f'C_power_length_{tag}'] = dict(reps=reps, present=present, results=res)


# ------------------------------------------------------------------ D: pooled power by number of participants
def exp_D(cal, present):
    # 1) per-participant error bank of Fisher z at two lengths and three true rho
    bank = {}
    for L in (365, 730):
        errs, ns = [], []
        for rho in (0.0, 0.15, 0.30):
            b = b_for(rho, cal)
            for _ in range(int(600 * REPS)):
                r, n = our_rho(*person(L, 3, TYPICAL, present=present, couple={(1, 2): b}, conf_targets=(1, 2))[:2])
                errs.append(math.atanh(r) - math.atanh(rho)); ns.append(n)
        errs, ns = np.array(errs), np.array(ns)
        nominal = float(np.mean(1 / np.sqrt(ns - 11)))
        bank[L] = dict(errs=errs, ns=ns, empirical_sd=float(errs.std()), nominal_se=nominal,
                       inflation=float(errs.std() / nominal), eligible_days_median=float(np.median(ns)),
                       share_eligible_180=float(np.mean(ns >= 180)))
    # 2) resample participants
    ks = [3, 5, 8, 10, 15, 20, 30]; mus = [0.0, 0.10, 0.15]; taus = [0.0, 0.05, 0.10]; reps = int(5000 * REPS)
    res = {}
    for L in (365, 730):
        E, Ns = bank[L]['errs'], bank[L]['ns']
        for mu in mus:
            for tau in taus:
                for k in ks:
                    hit05 = hit025 = 0
                    for _ in range(reps):
                        idx = rng.integers(len(E), size=k)
                        rho_i = np.clip(mu + tau * rng.standard_normal(k), -0.9, 0.9)
                        est = np.arctanh(rho_i) + E[idx]; se = 1 / np.sqrt(Ns[idx] - 11)
                        pooled, pse = random_effects(est, se); pz = 1 - norm.cdf(pooled / pse)
                        hit05 += pz < 0.05; hit025 += pz < 0.025
                    res[f'L{L}_mu{mu:.2f}_tau{tau:.2f}_k{k}'] = dict(p05=hit05 / reps, p025=hit025 / reps)
    R['D_power_pooled'] = dict(reps=reps, present=present,
                               bank={L: {k: v for k, v in d.items() if k not in ('errs', 'ns')} for L, d in bank.items()},
                               results=res)
    print('D', R['D_power_pooled']['bank'], flush=True)


# ------------------------------------------------------------------ E: semi-synthetic null on the real data
def exp_E(raw_path):
    sys.path.insert(0, '.')
    import analysis as A
    raw = pickle.load(open(raw_path, 'rb'))
    d0, d1 = date(2019, 1, 1), date(2026, 6, 18); days = [d0 + timedelta(i) for i in range((d1 - d0).days + 1)]
    env, es = raw['env'], [e[0] for e in raw['env']]
    envd = {}
    for d in days:
        t0 = datetime(d.year, d.month, d.day, 7); t1 = datetime(d.year, d.month, d.day, 22)
        v = A.energy_avg(A.window(env, es, t0, t1), t0, t1, 3600)
        if v is not None: envd[d] = v
    st = collections.defaultdict(float)
    for s0, s1, v in raw['steps']: st[s0.date()] += v
    col = lambda dd: np.array([dd.get(d, np.nan) for d in days], float)
    rhr = col({date.fromisoformat(k): v for k, v in raw['daily_median']['rhr'].items()})
    exr = col({date.fromisoformat(k): v for k, v in raw['daily_sum']['exercise'].items()})
    stp = col(dict(st)); e = col(envd); wd = np.array([d.weekday() for d in days])
    Zr, Zs, Zx = zscore(rhr), zscore(stp), zscore(exr)
    miss = np.isnan(e); t = np.arange(len(e)); filled = np.interp(t, t[~miss], e[~miss])
    F = np.fft.rfft(filled - filled.mean()); amp = np.abs(F)
    reps = int(1000 * REPS); p_ours, p_naive, rhos = [], [], []

    def run(series):
        Ze = zscore(series)
        m = ~np.isnan(Ze) & ~np.isnan(Zr) & ~np.isnan(Zs) & ~np.isnan(Zx)
        C = np.column_stack([wd_dummies(wd)[m], Zs[m], Zx[m]])
        r, ex, ey = partial_rank(Ze[m], Zr[m], C)
        mr = ~np.isnan(series) & ~np.isnan(rhr)
        return r, shift_p(ex, ey), pearsonr(series[mr], rhr[mr])[1]
    r_obs, p_obs, _ = run(e)
    for _ in range(reps):
        ph = rng.uniform(0, 2 * np.pi, len(F)); ph[0] = 0
        s = np.fft.irfft(amp * np.exp(1j * ph), len(filled)) + filled.mean(); s[miss] = np.nan
        r, p, pn = run(s); rhos.append(r); p_ours.append(p); p_naive.append(pn)
    R['E_semisynthetic'] = dict(reps=reps, observed_rho=r_obs, observed_p=p_obs,
                                fpr_ours=float(np.mean(np.array(p_ours) < 0.05)), fpr_naive=float(np.mean(np.array(p_naive) < 0.05)),
                                surrogate_rho_95=float(np.quantile(np.abs(rhos), 0.95)))
    FIG['E'] = dict(rhos=np.array(rhos), r_obs=r_obs)
    print('E', R['E_semisynthetic'], flush=True)


def main(raw_path, outdir):
    R['calibration_targets'] = CALIB; R['scenarios'] = SCENARIOS; R['quick'] = QUICK
    exp_A()
    exp_B()
    cal_typ = calibrate(TYPICAL, WEAR['typical']); cal_good = calibrate(TYPICAL, WEAR['good'])
    R['coupling_calibration'] = dict(typical=dict(b=cal_typ[0].tolist(), rho=cal_typ[1].tolist()),
                                     good=dict(b=cal_good[0].tolist(), rho=cal_good[1].tolist()))
    exp_C(cal_typ, WEAR['typical'], 'typical_wear')
    exp_C(cal_good, WEAR['good'], 'good_wear')
    exp_D(cal_typ, WEAR['typical'])
    exp_E(raw_path)
    json.dump(R, open(f'{outdir}/simulation.json', 'w'), indent=1, default=float)
    pickle.dump(FIG, open(f'{outdir}/simdata.pkl', 'wb'))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
