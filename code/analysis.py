"""All analyses for the within-person association paper.

Usage: python analysis.py <raw.pkl> <weather.json> <outdir>

Writes <outdir>/results.json (every number quoted in the manuscript) and
<outdir>/figdata.pkl (arrays the figure script draws).  Seeds are fixed.

Definitions used throughout (see Methods):
  * daily HRV       = median SDNN of readings starting 07:00–21:59, days with >=2 readings
  * daily noise     = energy-averaged environmental sound level 07:00–21:59, days with >=60 min coverage
  * within-person z = (x_d - mean(x over the prior 30 days)) / sd(prior 30 days), needs >=7 prior days
  * reading level   = each daytime SDNN reading classified like the app: ratio vs the prior 30 days of
                      readings (>=20), 'tight' if ratio < -0.5
"""
import sys, json, pickle, math, bisect, itertools, collections
from datetime import date, datetime, timedelta
import numpy as np
from scipy.stats import rankdata, spearmanr, ttest_1samp, ttest_ind, t as tdist

SEED = 20260929
rng = np.random.default_rng(SEED)
R = {}          # results
FIG = {}        # figure data


def energy_avg(samples, t0, t1, min_cover_s):
    """Energy-average dB of samples overlapping [t0, t1); None if coverage < min_cover_s."""
    e = w = 0.0
    for s0, s1, v in samples:
        a, b = max(s0, t0), min(s1, t1)
        if b > a:
            d = (b - a).total_seconds(); w += d; e += d * 10 ** (v / 10)
    return 10 * math.log10(e / w) if w >= min_cover_s else None


def window(samples, starts, t0, t1, pad=timedelta(hours=1)):
    lo = bisect.bisect_left(starts, t0 - pad); hi = bisect.bisect_right(starts, t1)
    return samples[lo:hi]


def steps_in(steps, starts, t0, t1):
    tot = 0.0
    for s0, s1, v in window(steps, starts, t0, t1, pad=timedelta(minutes=30)):
        a, b = max(s0, t0), min(s1, t1)
        if b > a and s1 > s0: tot += v * (b - a).total_seconds() / (s1 - s0).total_seconds()
    return tot


def resid(y, X):
    X = np.column_stack([np.ones(len(y)), X]); beta, *_ = np.linalg.lstsq(X, y, rcond=None); return y - X @ beta


def partial_rank(x, y, C):
    """Rank-based partial correlation of x and y given covariates C; returns (rho, ex, ey)."""
    ex, ey = resid(rankdata(x), C), resid(rankdata(y), C)
    return float(np.corrcoef(ex, ey)[0, 1]), ex, ey


def shift_p(ex, ey, n_perm=1000, min_shift=30):
    """Circular-shift null: roll one residual series against the other, preserving autocorrelation."""
    r = float(np.corrcoef(ex, ey)[0, 1]); n = len(ex)
    shifts = rng.integers(min_shift, n - min_shift, n_perm)
    null = np.array([np.corrcoef(np.roll(ex, s), ey)[0, 1] for s in shifts])
    return (int(np.sum(np.abs(null) >= abs(r))) + 1) / (n_perm + 1), null


def main(raw_path, weather_path, outdir):
    raw = pickle.load(open(raw_path, "rb"))
    hrv = raw['hrv']; env = raw['env']; phones = raw['phones']; steps = raw['steps']; workouts = raw['workouts']
    env_st = [e[0] for e in env]; ph_st = [p[0] for p in phones]; st_st = [s[0] for s in steps]

    # ---------------------------------------------------------------- daily series
    d0, d1 = date(2019, 1, 1), date(2026, 6, 18)
    days = [d0 + timedelta(i) for i in range((d1 - d0).days + 1)]
    idx = {d: i for i, d in enumerate(days)}
    series = {}
    by = collections.defaultdict(list)
    for h in hrv:
        if 7 <= h['start'].hour < 22: by[h['start'].date()].append(h['sdnn'])
    series['hrv'] = {d: float(np.median(v)) for d, v in by.items() if len(v) >= 2}
    for k, dd in raw['daily_median'].items(): series[k] = {date.fromisoformat(d): v for d, v in dd.items()}
    for k, dd in raw['daily_sum'].items(): series[k] = {date.fromisoformat(d): v for d, v in dd.items()}
    st_by = collections.defaultdict(float)
    for s0, s1, v in steps: st_by[s0.date()] += v
    series['steps'] = dict(st_by)

    def daily_level(samples, starts, h0, h1, cover):
        out = {}
        for d in days:
            t0 = datetime(d.year, d.month, d.day, h0); t1 = datetime(d.year, d.month, d.day) + timedelta(hours=h1)
            v = energy_avg(window(samples, starts, t0, t1), t0, t1, cover)
            if v is not None: out[d] = v
        return out
    series['env'] = daily_level(env, env_st, 7, 22, 3600)
    series['env_day'] = daily_level(env, env_st, 7, 19, 1800)
    series['env_eve'] = daily_level(env, env_st, 19, 24, 1800)
    series['phones'] = daily_level(phones, ph_st, 0, 24, 600)
    W = json.load(open(weather_path))['daily']
    for k, name in [('temperature_2m_max', 'tmax'), ('relative_humidity_2m_mean', 'humidity'), ('precipitation_sum', 'rain'),
                    ('sunshine_duration', 'sunshine')]:
        series[name] = {date.fromisoformat(t): v for t, v in zip(W['time'], W[k]) if v is not None}

    M = list(series)
    RAW = np.full((len(days), len(M)), np.nan)
    for j, k in enumerate(M):
        for d, v in series[k].items():
            if d in idx: RAW[idx[d], j] = v
    Z = np.full_like(RAW, np.nan); DEV = np.full_like(RAW, np.nan); BASE = np.full_like(RAW, np.nan)
    for i in range(len(days)):
        w = RAW[max(0, i - 30):i]
        if i == 0: continue
        cnt = np.sum(~np.isnan(w), 0)
        with np.errstate(all='ignore'):
            m = np.nanmean(w, 0); sd = np.nanstd(w, 0)
        ok = (cnt >= 7) & (sd > 0) & ~np.isnan(RAW[i])
        Z[i, ok] = (RAW[i, ok] - m[ok]) / sd[ok]; DEV[i, ok] = RAW[i, ok] - m[ok]; BASE[i, ok] = m[ok]
    col = {k: j for j, k in enumerate(M)}
    wd = np.array([d.weekday() for d in days]); WD = np.stack([(wd == k).astype(float) for k in range(6)], 1)

    R['data'] = dict(export_date=raw['export_date'], n_hrv=len(hrv), n_env=len(env), n_phones=len(phones),
                     n_step_records=len(steps), n_workouts=len(workouts), n_mindful=len(raw['mindful']),
                     days_per_series={k: int(np.sum(~np.isnan(RAW[:, col[k]]))) for k in M},
                     first_hrv=str(hrv[0]['start'].date()), last_hrv=str(hrv[-1]['start'].date()))
    hw = collections.defaultdict(list)
    for h in hrv: hw[h['hardware']].append(h['start'].date())
    R['data']['hardware'] = {k: dict(first=str(min(v)), last=str(max(v)), n=len(v)) for k, v in hw.items()}

    # ---------------------------------------------------------------- 1. measurement conditions of Apple SDNN
    dur = np.array([(h['end'] - h['start']).total_seconds() for h in hrv])
    rhr = series['rhr']
    dhr = np.array([np.mean(h['bpm']) - rhr[h['start'].date()] for h in hrv if len(h['bpm']) >= 10 and h['start'].date() in rhr])
    pre5 = np.array([steps_in(steps, st_st, h['start'] - timedelta(minutes=5), h['start']) for h in hrv])
    in_wo = sum(1 for h in hrv if any(a <= h['start'] <= b for a, b, _ in workouts))
    after = collections.Counter()
    for h in hrv:
        for a, b, _ in workouts:
            dm = (h['start'] - b).total_seconds() / 60
            if 0 < dm <= 30: after['0-30'] += 1; break
            if 30 < dm <= 60: after['30-60'] += 1; break
    per_day = collections.Counter(h['start'].date() for h in hrv)
    month_density = collections.defaultdict(list)
    for d, n in per_day.items(): month_density[f"{d.year}-{d.month:02d}"].append(n)
    R['conditions'] = dict(
        duration_s=dict(median=float(np.median(dur)), p10=float(np.percentile(dur, 10)), p90=float(np.percentile(dur, 90))),
        hr_minus_resting_bpm=dict(median=float(np.median(dhr)), p90=float(np.percentile(dhr, 90)), n=int(len(dhr))),
        steps_prior5min=dict(median=float(np.median(pre5)), share_lt20=float(np.mean(pre5 < 20))),
        during_workouts=in_wo, after_workouts=dict(after),
        night_share=float(np.mean([h['start'].hour < 6 for h in hrv])),
        readings_per_day_median_by_month={m: float(np.median(v)) for m, v in sorted(month_density.items())})
    FIG['conditions'] = dict(pre5=pre5, dhr=dhr, hours=np.array([h['start'].hour for h in hrv]))

    # ---------------------------------------------------------------- 2. positive control: weekend
    z = Z[:, col['hrv']]; pct = 100 * DEV[:, col['hrv']] / BASE[:, col['hrv']]
    ok = ~np.isnan(pct)
    wk = (wd >= 5)
    obs = float(np.mean(pct[ok & wk]) - np.mean(pct[ok & ~wk]))
    null = []
    for s in rng.integers(1, len(days) - 1, 2000):
        if s % 7 == 0: s += 1
        pz = np.roll(pct, s); o2 = ~np.isnan(pz)
        null.append(np.mean(pz[o2 & wk]) - np.mean(pz[o2 & ~wk]))
    null = np.array(null)
    R['weekend'] = dict(diff_pts=obs, p=(int(np.sum(np.abs(null) >= abs(obs))) + 1) / (len(null) + 1),
                        by_weekday={n: float(np.mean(pct[ok & (wd == k)])) for k, n in enumerate("Mon Tue Wed Thu Fri Sat Sun".split())},
                        n_days=int(ok.sum()))

    # ---------------------------------------------------------------- 3. naive weather groups vs circular-shift null
    tm = RAW[:, col['tmax']]; hu = RAW[:, col['humidity']]
    tan = np.full(len(days), np.nan)
    for i in range(30, len(days)): tan[i] = tm[i] - np.nanmean(tm[i - 30:i])
    groups = {'tmax_ge_33': lambda T, H, A: T >= 33, 'colder_5_than_prior30': lambda T, H, A: A <= -5,
              'hot30_humid70': lambda T, H, A: (T >= 30) & (H >= 70)}
    wres = {}; FIG['weather'] = {}
    for g, f in groups.items():
        sel = f(tm, hu, tan) & ok
        o = float(np.mean(pct[sel]))
        nl = []
        for s in rng.integers(60, len(days) - 60, 1000):
            sel2 = f(np.roll(tm, s), np.roll(hu, s), np.roll(tan, s)) & ok
            nl.append(np.mean(pct[sel2]))
        nl = np.array(nl); base = float(np.nanmean(pct[ok]))
        wres[g] = dict(n=int(sel.sum()), hrv_pct=o, null_lo=float(np.percentile(nl, 2.5)), null_hi=float(np.percentile(nl, 97.5)),
                       p=(int(np.sum(np.abs(nl - base) >= abs(o - base))) + 1) / (len(nl) + 1))
        FIG['weather'][g] = dict(obs=o, null=nl)
    R['weather_groups'] = wres

    # ---------------------------------------------------------------- 4. reading-level measurement context
    hv_t = [h['start'] for h in hrv]; hv_v = [h['sdnn'] for h in hrv]
    rows = []
    for i, h in enumerate(hrv):
        t = h['start']
        if not (7 <= t.hour < 22): continue
        lo = bisect.bisect_left(hv_t, t - timedelta(days=30))
        win = hv_v[lo:i]
        if len(win) < 20: continue
        ratio = (h['sdnn'] - np.mean(win)) / max(np.std(win), 1)
        n60 = energy_avg(window(env, env_st, t - timedelta(minutes=60), t), t - timedelta(minutes=60), t, 600)
        if n60 is None: continue
        s60 = steps_in(steps, st_st, t - timedelta(minutes=60), t)
        rows.append((t, n60, s60, ratio < -0.5))
    t_arr = np.array([r[0].date().toordinal() for r in rows]); n_arr = np.array([r[1] for r in rows])
    s_arr = np.array([r[2] for r in rows]); tight = np.array([r[3] for r in rows], float)
    hour = np.array([r[0].hour for r in rows])
    uniq_days = np.unique(t_arr); day_rows = {d: np.where(t_arr == d)[0] for d in uniq_days}

    def boot_diff(maskA, maskB, n=2000):
        """Day-cluster bootstrap CI for share(A) - share(B)."""
        ests = []
        for _ in range(n):
            pick = rng.choice(uniq_days, len(uniq_days))
            ii = np.concatenate([day_rows[d] for d in pick])
            a, b = maskA[ii], maskB[ii]
            if a.sum() and b.sum(): ests.append(tight[ii][a].mean() - tight[ii][b].mean())
        return float(np.percentile(ests, 2.5)), float(np.percentile(ests, 97.5))
    q = np.quantile(n_arr, [.25, .5, .75])
    quart = np.digitize(n_arr, q)
    ctx = dict(n_readings=len(rows), n_days=int(len(uniq_days)), noise_cuts=[float(x) for x in q],
               tight_by_noise_quartile=[float(tight[quart == k].mean()) for k in range(4)],
               n_by_noise_quartile=[int((quart == k).sum()) for k in range(4)])
    ctx['loud_minus_quiet'] = float(tight[quart == 3].mean() - tight[quart == 0].mean())
    ctx['loud_minus_quiet_ci'] = boot_diff(quart == 3, quart == 0)
    bins = [(0, 300), (300, 1000), (1000, 2000), (2000, 1e9)]
    ctx['tight_by_steps'] = [dict(lo=a, hi=b if b < 1e9 else None, n=int(((s_arr >= a) & (s_arr < b)).sum()),
                                  share=float(tight[(s_arr >= a) & (s_arr < b)].mean())) for a, b in bins]
    sed = s_arr < 300; walk = s_arr >= 1000
    ctx['sedentary'] = dict(quiet=float(tight[sed & (quart == 0)].mean()), loud=float(tight[sed & (quart == 3)].mean()),
                            n_quiet=int((sed & (quart == 0)).sum()), n_loud=int((sed & (quart == 3)).sum()),
                            ci=boot_diff(sed & (quart == 3), sed & (quart == 0)))
    ctx['walked'] = dict(n_quiet=int((walk & (quart == 0)).sum()), n_loud=int((walk & (quart == 3)).sum()),
                         loud=float(tight[walk & (quart == 3)].mean()))
    wq = np.quantile(n_arr[walk], [1 / 3, 2 / 3]); wt = np.digitize(n_arr, wq)
    ctx['walked_noise_tertiles'] = [dict(n=int((walk & (wt == k)).sum()), share=float(tight[walk & (wt == k)].mean())) for k in range(3)]
    strata = {}
    for a, b in [(7, 10), (10, 13), (13, 16), (16, 19), (19, 22)]:
        m = (hour >= a) & (hour < b); qq = np.quantile(n_arr[m], [.25, .75])
        strata[f"{a:02d}-{b:02d}"] = dict(quiet=float(tight[m & (n_arr < qq[0])].mean()), loud=float(tight[m & (n_arr >= qq[1])].mean()), n=int(m.sum()))
    ctx['time_of_day'] = strata
    R['reading_context'] = ctx
    FIG['context'] = dict(noise=n_arr, steps=s_arr, tight=tight, quart=quart)

    # ---------------------------------------------------------------- 5. noise -> resting HR (daily)
    def daily_partial(xk, yk, controls, lag=0, rows_mask=None):
        xa = Z[:len(days) - lag, col[xk]]; yb = Z[lag:, col[yk]]
        C = np.column_stack([WD[lag:]] + [Z[lag:, col[c]:col[c] + 1] for c in controls]) if controls else WD[lag:]
        okk = ~np.isnan(xa) & ~np.isnan(yb) & ~np.isnan(C).any(1)
        if rows_mask is not None: okk &= rows_mask[lag:]
        r, ex, ey = partial_rank(xa[okk], yb[okk], C[okk])
        return r, ex, ey, okk
    nr = {}
    xa, yb, stz, exz = (Z[:, col[k]] for k in ('env', 'rhr', 'steps', 'exercise'))
    base_ok = ~np.isnan(xa) & ~np.isnan(yb) & ~np.isnan(stz) & ~np.isnan(exz)
    nr['n_days'] = int(base_ok.sum())
    specs = {'none': [], 'steps': [stz], 'steps_exercise': [stz, exz], 'steps_weekday': [stz, WD], 'steps_exercise_weekday': [stz, exz, WD]}
    for name, cs in specs.items():
        X = np.column_stack([c if c.ndim > 1 else c[:, None] for c in cs])[base_ok] if cs else np.zeros((base_ok.sum(), 0))
        r, ex, ey = partial_rank(xa[base_ok], yb[base_ok], X) if cs else (float(np.corrcoef(rankdata(xa[base_ok]), rankdata(yb[base_ok]))[0, 1]), None, None)
        entry = dict(rho=r)
        if name == 'steps_exercise_weekday':
            p, _ = shift_p(ex, ey); entry['p'] = p
        nr[name] = entry
    dev_rhr = DEV[:, col['rhr']]
    ter = {}
    sz = stz[base_ok]; qs = np.quantile(sz, [1 / 3, 2 / 3])
    for label, m in [('fewer_steps', sz < qs[0]), ('usual_steps', (sz >= qs[0]) & (sz < qs[1])), ('more_steps', sz >= qs[1])]:
        xx = xa[base_ok][m]; yy = yb[base_ok][m]; dv = dev_rhr[base_ok][m]
        q1, q3 = np.quantile(xx, [.25, .75])
        ter[label] = dict(n=int(m.sum()), rho=float(np.corrcoef(rankdata(xx), rankdata(yy))[0, 1]),
                          dev_loud=float(np.nanmean(dv[xx >= q3])), dev_quiet=float(np.nanmean(dv[xx <= q1])))
    nr['step_terciles'] = ter
    by_year = {}
    yrs = np.array([d.year for d in days])
    for y in range(2020, 2027):
        m = base_ok & (yrs == y)
        if m.sum() >= 60:
            by_year[y] = dict(n=int(m.sum()), rho=float(np.corrcoef(rankdata(xa[m]), rankdata(yb[m]))[0, 1]))
    nr['by_year'] = by_year
    for part in ('env_day', 'env_eve'):
        r, *_ = daily_partial(part, 'rhr', ['steps', 'exercise']); nr[f'partial_{part}'] = r
    r, ex, ey, _ = daily_partial('env', 'rhr', ['steps'], lag=1); nr['next_day_partial'] = r
    for yk in ('rhr', 'walkHR'):
        wins = {}
        for end in ['2022-06-30', '2022-12-31', '2023-06-30', '2023-12-31', '2024-06-30', '2026-06-18']:
            e = idx[date.fromisoformat(end)]
            for L in (90, 180):
                m = np.zeros(len(days), bool); m[max(0, e - L + 1):e + 1] = True
                x2, y2 = Z[:, col['env']], Z[:, col[yk]]
                okk = m & ~np.isnan(x2) & ~np.isnan(y2) & ~np.isnan(stz)
                if okk.sum() < 40:
                    wins[f"{end}_{L}"] = dict(n=int(okk.sum())); continue
                C = np.column_stack([rankdata(stz[okk]), WD[okk]])
                rr, e1, e2 = partial_rank(x2[okk], y2[okk], C)
                p, _ = shift_p(e1, e2, 1000, min_shift=10)
                dv = DEV[okk, col[yk]]; xx = x2[okk]; q1, q3 = np.quantile(xx, [.25, .75])
                wins[f"{end}_{L}"] = dict(n=int(okk.sum()), rho=rr, p=p, dev_loud=float(np.nanmean(dv[xx >= q3])), dev_quiet=float(np.nanmean(dv[xx <= q1])))
        nr[f'windows_{yk}'] = wins
    R['noise_rhr'] = nr
    FIG['noise_rhr'] = dict(env_z=xa[base_ok], rhr_dev=dev_rhr[base_ok], steps_z=stz[base_ok])

    # ---------------------------------------------------------------- 6. all-pairs scan
    scan_metrics = ['hrv', 'rhr', 'walkHR', 'spo2', 'walkSpeed', 'stepLen', 'doubleSupport', 'asym', 'stairUp',
                    'steps', 'exercise', 'stand', 'flights', 'phones', 'env', 'tmax', 'humidity', 'sunshine', 'daylight']
    fam = dict(hrv='cardiac', rhr='cardiac', walkHR='cardiac', spo2='spo2', walkSpeed='gait', stepLen='gait', doubleSupport='gait',
               asym='gait', stairUp='gait', steps='activity', exercise='activity', stand='activity', flights='activity',
               phones='audio', env='audio', tmax='weather', humidity='weather', sunshine='weather', daylight='light')
    si = col['steps']; res = []; scan_aux = []      # scan_aux keeps each test's residuals for section 9
    for a, b in itertools.permutations(scan_metrics, 2):
        for lag in (0, 1):
            if lag == 0 and scan_metrics.index(a) > scan_metrics.index(b): continue
            xa2 = Z[:len(days) - lag, col[a]]; yb2 = Z[lag:, col[b]]
            ctrl = [WD[lag:]]
            if 'steps' not in (a, b): ctrl.append(Z[lag:, si:si + 1])
            if lag: ctrl.append(Z[:len(days) - 1, col[b]:col[b] + 1])
            C = np.column_stack(ctrl)
            okk = ~np.isnan(xa2) & ~np.isnan(yb2) & ~np.isnan(C).any(1)
            n = int(okk.sum())
            if n < 300: continue
            r, ex, ey = partial_rank(xa2[okk], yb2[okk], C[okk])
            p, _ = shift_p(ex, ey)
            scan_aux.append((ex, ey, C.shape[1]))
            h = n // 2
            r1 = float(np.corrcoef(ex[:h], ey[:h])[0, 1]); r2 = float(np.corrcoef(ex[h:], ey[h:])[0, 1])
            xs = xa2[okk]; dv = DEV[lag:, col[b]][okk]; q1, q3 = np.quantile(xs, [.25, .75])
            res.append(dict(x=a, y=b, lag=lag, n=n, rho=r, p=p, r1=r1, r2=r2, same_family=fam[a] == fam[b],
                            fam_x=fam[a], fam_y=fam[b], eff_dev=float(np.nanmean(dv[xs >= q3]) - np.nanmean(dv[xs <= q1]))))
    ps = np.array([x['p'] for x in res]); order = np.argsort(ps); m = len(ps)
    kmax = max([k for k in range(m) if ps[order[k]] <= (k + 1) / m * 0.05], default=-1)
    passed = np.zeros(m, bool); passed[order[:kmax + 1]] = True
    for x, pz in zip(res, passed):
        x['fdr'] = bool(pz)
        x['stable'] = bool(pz and abs(x['rho']) >= 0.10 and np.sign(x['r1']) == np.sign(x['r2']) and min(abs(x['r1']), abs(x['r2'])) >= 0.05)
    R['scan'] = dict(n_metrics=len(scan_metrics), n_tests=m, n_fdr=int(passed.sum()), n_stable=int(sum(x['stable'] for x in res)),
                     n_stable_within=int(sum(x['stable'] and x['same_family'] for x in res)),
                     n_stable_cross=int(sum(x['stable'] and not x['same_family'] for x in res)),
                     stable=[x for x in res if x['stable']],
                     weather_light_any_fdr=[x for x in res if x['fdr'] and ('weather' in (x['fam_x'], x['fam_y']) or 'light' in (x['fam_x'], x['fam_y']))],
                     hrv_cross_stable=[x for x in res if x['stable'] and not x['same_family'] and 'hrv' in (x['x'], x['y'])])
    FIG['scan'] = res

    # ---------------------------------------------------------------- 7. long-horizon change
    events = []
    for k in ['rhr', 'walkHR', 'hrv', 'steps', 'exercise', 'walkSpeed', 'stand']:
        bym = collections.defaultdict(list)
        for d, v in series[k].items(): bym[(d.year, d.month)].append(v)
        months = sorted(mm for mm, v in bym.items() if len(v) >= 10)
        for i, mm in enumerate(months):
            prev = [float(np.median(bym[p])) for p in months[max(0, i - 6):i]]
            if len(prev) < 4: continue
            med = float(np.median(prev)); mad = float(np.median(np.abs(np.array(prev) - med))) * 1.4826
            cur = float(np.median(bym[mm])); zz = (cur - med) / max(mad, abs(med) * 0.02, 1e-6)
            if abs(zz) >= 3: events.append(dict(month=f"{mm[0]}-{mm[1]:02d}", metric=k, value=cur, usual=med, pct=100 * (cur / med - 1)))
    R['long_horizon'] = dict(events=events,
                             monthly={k: {f"{y}-{mo:02d}": float(np.median(v)) for (y, mo), v in sorted(
                                 {kk: vv for kk, vv in _bymonth(series[k]).items() if len(vv) >= 10}.items())} for k in ['rhr', 'walkHR', 'hrv', 'exercise', 'steps']})

    # ---------------------------------------------------------------- 8. context of the 2026 shift and of the sampling change
    # Descriptive only; placed last so that it draws no random numbers and leaves every earlier result unchanged.
    R['long_horizon']['n_events'] = len(events)
    R['long_horizon']['n_events_by_metric'] = dict(collections.Counter(e['metric'] for e in events))
    months26 = [f"2026-{m:02d}" for m in range(1, 7)]
    wo26 = collections.defaultdict(lambda: dict(n=0, n_running=0, minutes=0.0))
    for a, b, typ in workouts:
        if a.year == 2026:
            w = wo26[f"{a.year}-{a.month:02d}"]; w['n'] += 1; w['n_running'] += typ == 'Running'; w['minutes'] += (b - a).total_seconds() / 60
    ex_s, ws_s = series['exercise'], series['walkSpeed']
    def month_stat(s, m, f): 
        v = [x for d, x in s.items() if f"{d.year}-{d.month:02d}" == m]; return float(f(v)) if v else None
    def span_mean(s, a, b):
        v = [x for d, x in s.items() if a <= d <= b]; return dict(mean=float(np.mean(v)), n=len(v)) if v else None
    per_day_2026 = {d: n for d, n in per_day.items() if d.year == 2026}
    jump = min(d for d, n in per_day_2026.items() if n >= 40)          # first day with at least 40 SDNN readings
    era = lambda h: 'after' if h['start'].date() >= jump else ('before' if h['start'].date() >= date(2026, 1, 1) else None)
    eras = {}
    for name in ('before', 'after'):
        ii = [i for i, h in enumerate(hrv) if era(h) == name]
        dd = [n for d, n in per_day_2026.items() if (d >= jump) == (name == 'after')]
        eras[name] = dict(n_readings=len(ii), n_days=len(dd), readings_per_day_median=float(np.median(dd)),
                          night_share=float(np.mean([hrv[i]['start'].hour < 7 or hrv[i]['start'].hour >= 22 for i in ii])),
                          share_lt20_steps_prior5min=float(np.mean(pre5[ii] < 20)),
                          os=sorted({hrv[i]['os'] for i in ii}))
    os_first = {}
    for h in hrv:
        if h['start'].year == 2026: os_first.setdefault(h['os'], str(h['start'].date()))
    sleep_h = collections.defaultdict(float)
    for a, b in raw.get('sleep', []): sleep_h[b.date()] += (b - a).total_seconds() / 3600
    nights = [d for d, hh in sleep_h.items() if hh >= 3 and d.year == 2026]
    af = raw.get('af_burden', []); bm = [x for x in raw.get('body_mass', []) if x[0].year >= 2025]
    R['context_2026'] = dict(
        workouts_by_year={str(y): n for y, n in sorted(collections.Counter(a.year for a, _, _ in workouts).items())},
        workouts_2026_by_month={m: dict(n=wo26[m]['n'], n_running=int(wo26[m]['n_running']), minutes=round(wo26[m]['minutes'])) for m in months26},
        n_runs_2026=int(sum(w['n_running'] for w in wo26.values())),
        exercise_min_by_month={m: dict(median=month_stat(ex_s, m, np.median), mean=month_stat(ex_s, m, np.mean)) for m in months26},
        walk_speed_median_by_month={m: month_stat(ws_s, m, np.median) for m in months26},
        resting_hr_mean_by_fortnight={f"{a}..{b}": span_mean(series['rhr'], date.fromisoformat(a), date.fromisoformat(b)) for a, b in
                                      [('2026-01-18', '2026-01-31'), ('2026-02-01', '2026-02-14'), ('2026-02-15', '2026-02-28'),
                                       ('2026-03-01', '2026-03-14'), ('2026-03-15', '2026-03-31')]},
        os_first_seen=os_first,
        body_mass_entries_since_2025=[dict(date=str(t.date()), value=v, unit=u) for t, v, u in bm],
        sampling_jump=dict(date=str(jump), readings_previous_day=int(per_day.get(jump - timedelta(1), 0)), eras=eras,
                           share_of_reading_level_rows=float(np.mean([r[0].date() >= jump for r in rows])),
                           n_reading_level_rows=int(sum(r[0].date() >= jump for r in rows)),
                           n_reading_level_days=len({r[0].date() for r in rows if r[0].date() >= jump})),
        af_burden=dict(n_weeks=len(af), first_week_start=str(af[0][0].date()) if af else None, last_week_end=str(af[-1][1].date()) if af else None,
                       values_pct=sorted({round(v, 2) for _, _, v in af})),
        watch_sleep_nights_2026=dict(before_jump=sum(d < jump for d in nights), after_jump=sum(d >= jump for d in nights)))


    # ---------------------------------------------------------------- 9. sensitivity of the screen to the null and to thresholds
    # Everything from here on uses its own random stream, so no result above depends on it.
    rng2 = np.random.default_rng(SEED + 1)

    def bh_pass(pv, q=0.05, yekutieli=False):
        pv = np.asarray(pv); mm = len(pv); o = np.argsort(pv); c = float(np.sum(1 / np.arange(1, mm + 1))) if yekutieli else 1.0
        kk = max([k for k in range(mm) if pv[o[k]] <= (k + 1) / mm * q / c], default=-1)
        out = np.zeros(mm, bool); out[o[:kk + 1]] = True; return out

    def exact_shift_p(ex, ey, min_shift=30):
        """Circular-shift p over every admissible shift (the limit of shift_p); also returns the number of shifts."""
        a_, b_ = ex - ex.mean(), ey - ey.mean(); nn = len(a_); den = np.linalg.norm(a_) * np.linalg.norm(b_)
        cc = np.fft.irfft(np.conj(np.fft.rfft(a_)) * np.fft.rfft(b_), nn) / den
        null = cc[min_shift:nn - min_shift + 1]; r0 = float(np.dot(a_, b_) / den)
        return (int(np.sum(np.abs(null) >= abs(r0) - 1e-12)) + 1) / (len(null) + 1), len(null)

    def phase_p(ex, ey, n_sur=5000, chunk=1000):
        """Phase-randomized surrogates of one residual series: same spectrum, no alignment, no limit on their number."""
        a_, b_ = ex - ex.mean(), ey - ey.mean(); nn = len(a_); b_ = b_ / np.linalg.norm(b_)
        amp = np.abs(np.fft.rfft(a_)); r0 = float(np.dot(a_, b_) / np.linalg.norm(a_)); hits = 0
        for _ in range(n_sur // chunk):
            ph = rng2.uniform(0, 2 * np.pi, (chunk, len(amp))); ph[:, 0] = 0
            if nn % 2 == 0: ph[:, -1] = 0
            sur = np.fft.irfft(amp * np.exp(1j * ph), nn, axis=1); sur -= sur.mean(1, keepdims=True)
            hits += int(np.sum(np.abs(sur @ b_ / np.linalg.norm(sur, axis=1)) >= abs(r0)))
        return (hits + 1) / (n_sur + 1)

    p_primary = np.array([x['p'] for x in res]); p_exact, n_shifts, p_phase, p_param, p_raw, ac1 = [], [], [], [], [], []
    for x, (ex, ey, kcov) in zip(res, scan_aux):
        pe, ns = exact_shift_p(ex, ey); p_exact.append(pe); n_shifts.append(ns); p_phase.append(phase_p(ex, ey))
        tt = x['rho'] * math.sqrt((x['n'] - 2 - kcov) / (1 - x['rho'] ** 2)); p_param.append(float(2 * tdist.sf(abs(tt), x['n'] - 2 - kcov)))
        xr = RAW[:len(days) - x['lag'], col[x['x']]]; yr = RAW[x['lag']:, col[x['y']]]; okr = ~np.isnan(xr) & ~np.isnan(yr)
        p_raw.append(float(spearmanr(xr[okr], yr[okr])[1]))
        ac1.append((float(np.corrcoef(ex[:-1], ex[1:])[0, 1]), float(np.corrcoef(ey[:-1], ey[1:])[0, 1])))
    keep_rule = lambda x, thr=0.10: abs(x['rho']) >= thr and np.sign(x['r1']) == np.sign(x['r2']) and min(abs(x['r1']), abs(x['r2'])) >= 0.05
    name_of = lambda x: f"{x['x']}|{x['y']}|lag{x['lag']}"

    def summarize(pv, with_rule=True):
        pv = np.asarray(pv); out = dict(nominal_p05=int(np.sum(pv < 0.05)))
        for tag, yk in (('bh', False), ('by', True)):
            f = bh_pass(pv, yekutieli=yk); out[tag] = int(f.sum())
            if with_rule: out[f'retained_{tag}'] = int(sum(keep_rule(x) for x, ff in zip(res, f) if ff))
        return out
    sens = dict(primary_random_1000=summarize(p_primary), exhaustive_shift=summarize(p_exact), phase_randomized_5000=summarize(p_phase),
                parametric_t=summarize(p_param), raw_values_spearman=summarize(p_raw, with_rule=False))
    retained = lambda pv: {name_of(x) for x, ff in zip(res, bh_pass(pv)) if ff and keep_rule(x)}
    base = retained(p_primary)
    sens['retained_only_with_parametric_t'] = sorted(retained(p_param) - base); sens['retained_only_with_phase'] = sorted(retained(p_phase) - base)
    sens['retained_only_with_primary'] = sorted(base - retained(p_param))
    floor_primary = 1 / 1001
    sens['primary_bh_threshold'] = float(passed.sum() / m * 0.05)
    sens['retained_at_primary_floor'] = int(sum(x['stable'] and abs(x['p'] - floor_primary) < 1e-12 for x in res))
    sens['fdr_at_primary_floor'] = int(sum(x['fdr'] and abs(x['p'] - floor_primary) < 1e-12 for x in res))
    sens['n_shifts'] = dict(min=int(min(n_shifts)), max=int(max(n_shifts)))
    sens['retained_by_rho_threshold'] = {f"{thr:.2f}": int(sum(x['fdr'] and keep_rule(x, thr) for x in res)) for thr in (0.05, 0.08, 0.10, 0.12, 0.15)}
    sens['residual_lag1_autocorrelation'] = dict(median_abs_x=float(np.median([abs(a_) for a_, _ in ac1])), median_abs_y=float(np.median([abs(b_) for _, b_ in ac1])),
                                                  max_abs=float(max(max(abs(a_), abs(b_)) for a_, b_ in ac1)))
    for x, pe, ns, pp, pq in zip(res, p_exact, n_shifts, p_phase, p_param):
        if {x['x'], x['y']} == {'env', 'rhr'} and x['lag'] == 0:
            sens['noise_rhr_in_screen'] = dict(n=x['n'], rho=x['rho'], p_primary=x['p'], p_exhaustive=pe, n_shifts=ns, p_phase=pp, p_parametric=pq)
    R['scan_sensitivity'] = sens

    # ---------------------------------------------------------------- 10. reading level: noise gradient adjusted for prior steps
    r_t = [r[0] for r in rows]
    s5 = np.array([steps_in(steps, st_st, t - timedelta(minutes=5), t) for t in r_t])
    s15 = np.array([steps_in(steps, st_st, t - timedelta(minutes=15), t) for t in r_t])
    after_jump = np.array([t.date() >= jump for t in r_t])
    HRS = np.stack([(hour >= a) & (hour < b) for a, b in [(10, 13), (13, 16), (16, 19), (19, 22)]], 1).astype(float)
    n10 = (n_arr - n_arr.mean()) / 10
    designs = collections.OrderedDict([('noise', [n10]), ('noise_hour', [n10, HRS]), ('noise_hour_steps5', [n10, HRS, np.log1p(s5)]),
                                       ('noise_hour_steps15', [n10, HRS, np.log1p(s15)]), ('noise_hour_steps60', [n10, HRS, np.log1p(s_arr)])])
    designs = {k: np.column_stack([np.ones(len(n10))] + v) for k, v in designs.items()}

    def logit_beta(X, y, iters=12):
        beta = np.zeros(X.shape[1])
        for _ in range(iters):
            pr = 1 / (1 + np.exp(-X @ beta)); W = pr * (1 - pr)
            beta = beta + np.linalg.solve(X.T @ (X * W[:, None]) + 1e-9 * np.eye(X.shape[1]), X.T @ (y - pr))
        return beta

    def noise_models(mask, n_boot=1000):
        ii = np.where(mask)[0]; ud = np.unique(t_arr[ii]); dr = {d: ii[t_arr[ii] == d] for d in ud}
        est = {k: float(logit_beta(X[ii], tight[ii])[1]) for k, X in designs.items()}
        bs = {k: [] for k in designs}
        for _ in range(n_boot):
            jj = np.concatenate([dr[d] for d in rng2.choice(ud, len(ud))])
            for k, X in designs.items(): bs[k].append(logit_beta(X[jj], tight[jj])[1])
        out = dict(n_readings=int(len(ii)), n_days=int(len(ud)), n_boot=n_boot)
        for k in designs:
            lo, hi = np.percentile(bs[k], [2.5, 97.5]); out[k] = dict(odds_ratio_per_10dBA=math.exp(est[k]), ci=[math.exp(lo), math.exp(hi)])
        for k in ('noise_hour_steps5', 'noise_hour_steps15', 'noise_hour_steps60'):
            share = 1 - np.array(bs[k]) / np.array(bs['noise_hour']); lo, hi = np.percentile(share, [2.5, 97.5])
            out[k]['share_of_log_odds_removed'] = float(1 - est[k] / est['noise_hour']); out[k]['share_removed_ci'] = [float(lo), float(hi)]
        return out
    rm = dict(all=noise_models(np.ones(len(tight), bool)), before_sampling_change=noise_models(~after_jump), after_sampling_change=noise_models(after_jump))
    rm['strata'] = [dict(steps_lo=a, steps_hi=b if b < 1e9 else None,
                         by_noise_quartile=[dict(n=int(((s_arr >= a) & (s_arr < b) & (quart == k)).sum()),
                                                 share=float(tight[(s_arr >= a) & (s_arr < b) & (quart == k)].mean())) for k in range(4)])
                    for a, b in [(0, 300), (300, 1000), (1000, 1e9)]]
    mid = (s_arr >= 300) & (s_arr < 1000)
    def boot_diff2(maskA, maskB, n=2000):
        ests = []
        for _ in range(n):
            jj = np.concatenate([day_rows[d] for d in rng2.choice(uniq_days, len(uniq_days))]); a_, b_ = maskA[jj], maskB[jj]
            if a_.sum() and b_.sum(): ests.append(tight[jj][a_].mean() - tight[jj][b_].mean())
        return [float(np.percentile(ests, 2.5)), float(np.percentile(ests, 97.5))]
    rm['mid_steps_loud_minus_quiet'] = dict(diff=float(tight[mid & (quart == 3)].mean() - tight[mid & (quart == 0)].mean()),
                                            ci=boot_diff2(mid & (quart == 3), mid & (quart == 0)))
    for name, mk in (('before_sampling_change', ~after_jump), ('after_sampling_change', after_jump)):
        qq = np.quantile(n_arr[mk], [.25, .75]); lo_, hi_ = mk & (n_arr < qq[0]), mk & (n_arr >= qq[1])
        rm[name]['quartile_contrast'] = dict(loud_minus_quiet=float(tight[hi_].mean() - tight[lo_].mean()),
                                             sedentary_loud_minus_quiet=float(tight[hi_ & sed].mean() - tight[lo_ & sed].mean()),
                                             n_sedentary_loud=int((hi_ & sed).sum()), n_sedentary_quiet=int((lo_ & sed).sum()),
                                             share_low=float(tight[mk].mean()))
    R['reading_models'] = rm

    # ---------------------------------------------------------------- 11. the weather groupings under textbook tests
    wn = {}
    for g, f in groups.items():
        sel = f(tm, hu, tan) & ok
        wn[g] = dict(n=int(sel.sum()), sd_pct=float(np.std(pct[sel], ddof=1)), p_one_sample_t=float(ttest_1samp(pct[sel], 0).pvalue),
                     p_welch_vs_other_days=float(ttest_ind(pct[sel], pct[ok & ~sel], equal_var=False).pvalue))
    R['weather_textbook'] = dict(groups=wn, sd_pct_all_days=float(np.std(pct[ok], ddof=1)))

    # ---------------------------------------------------------------- 12. noise -> resting HR in beats per minute and adjusted subgroups
    dx, dy = DEV[:, col['env']], DEV[:, col['rhr']]
    Xb = np.column_stack([np.ones(base_ok.sum()), dx[base_ok], stz[base_ok], exz[base_ok], WD[base_ok]])
    slope = float(np.linalg.lstsq(Xb, dy[base_ok], rcond=None)[0][1])
    ez = xa[base_ok]; q1e, q3e = np.quantile(ez, [.25, .75])
    dy_base = dy[base_ok]
    dy_adj_all = resid(dy_base, np.column_stack([stz[base_ok], exz[base_ok], WD[base_ok]])) + float(np.mean(dy_base))
    R['noise_rhr']['effect_bpm'] = dict(
        n=int(base_ok.sum()), slope_bpm_per_10dBA=10 * slope,
        dev_loudest_quarter=float(np.mean(dy_base[ez >= q3e])), dev_quietest_quarter=float(np.mean(dy_base[ez <= q1e])),
        adj_dev_loudest_quarter=float(np.mean(dy_adj_all[ez >= q3e])), adj_dev_quietest_quarter=float(np.mean(dy_adj_all[ez <= q1e])))
    ter_adj = {}
    dy_adj_we = resid(dy_base, np.column_stack([exz[base_ok], WD[base_ok]])) + float(np.mean(dy_base))
    for label, m in [('fewer_steps', sz < qs[0]), ('usual_steps', (sz >= qs[0]) & (sz < qs[1])), ('more_steps', sz >= qs[1])]:
        xx = xa[base_ok][m]; yy = yb[base_ok][m]; dv_a = dy_adj_we[m]
        q1, q3 = np.quantile(xx, [.25, .75])
        r_a, _, _ = partial_rank(xx, yy, np.column_stack([exz[base_ok][m], WD[base_ok][m]]))
        ter_adj[label] = dict(n=int(m.sum()), rho=r_a,
                              adj_dev_loud=float(np.mean(dv_a[xx >= q3])), adj_dev_quiet=float(np.mean(dv_a[xx <= q1])))
    R['noise_rhr']['step_terciles_adjusted'] = ter_adj
    by_year_adj = {}
    for y in range(2020, 2027):
        m = base_ok & (yrs == y)
        if m.sum() >= 60:
            r_y, _, _ = partial_rank(xa[m], yb[m], np.column_stack([stz[m], exz[m], WD[m]]))
            by_year_adj[y] = dict(n=int(m.sum()), rho=r_y)
    R['noise_rhr']['by_year_adjusted'] = by_year_adj
    xa_l1, yb_l1 = Z[:-1, col['env']], Z[1:, col['rhr']]
    C_l1_screen = np.column_stack([WD[1:], Z[1:, col['steps']], Z[:-1, col['rhr']]])
    ok_l1s = ~np.isnan(xa_l1) & ~np.isnan(yb_l1) & ~np.isnan(C_l1_screen).any(1)
    C_l1_full = np.column_stack([WD[1:], Z[1:, col['steps']], Z[1:, col['exercise']], Z[:-1, col['rhr']]])
    ok_l1f = ~np.isnan(xa_l1) & ~np.isnan(yb_l1) & ~np.isnan(C_l1_full).any(1)
    R['noise_rhr']['next_day_with_baseline'] = dict(
        screen_spec=dict(n=int(ok_l1s.sum()), rho=partial_rank(xa_l1[ok_l1s], yb_l1[ok_l1s], C_l1_screen[ok_l1s])[0]),
        full_spec=dict(n=int(ok_l1f.sum()), rho=partial_rank(xa_l1[ok_l1f], yb_l1[ok_l1f], C_l1_full[ok_l1f])[0]))
    R['weekend']['by_weekday_note'] = 'percentage deviation of daytime HRV from the prior-30-day mean'

    json.dump(R, open(f"{outdir}/results.json", "w"), indent=1, default=str)
    pickle.dump(FIG, open(f"{outdir}/figdata.pkl", "wb"))
    print(json.dumps({k: R[k] for k in ('weekend', 'weather_groups')}, indent=1, default=str)[:3000])


def _bymonth(s):
    out = collections.defaultdict(list)
    for d, v in s.items(): out[(d.year, d.month)].append(v)
    return out


if __name__ == "__main__":
    main(*sys.argv[1:4])
