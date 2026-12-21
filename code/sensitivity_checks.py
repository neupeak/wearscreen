"""Targeted sensitivity analyses (read-only on locked outputs).

1. Pre-May 15, 2026 459-test development-record screen (excluding the 35 high-density AFib History days).
2. Mixed-truth 19-metric screen recall at weaker planted signals (rho = 0.10, 0.15, 0.20)
   plus effect-size gate sensitivity (|rho| >= 0.05, 0.10, 0.15).
3. Full-record 459-test screen comparing default (unranked) vs rank-transformed continuous
   covariates under deterministic exhaustive FFT circular shifts (Table S12).

Writes: output/sensitivity_checks.json
"""
from __future__ import annotations

import collections
import itertools
import json
import math
import pathlib
import pickle
import sys
import time
from datetime import date, datetime, timedelta

import numpy as np
from scipy.stats import rankdata, skew

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "output"
sys.path.insert(0, str(ROOT / "code"))

import analysis as AN
import simulation_benchmark as SN


def run_pre_afib_screen() -> dict:
    """Re-run the exact 459-test discovery screen truncating calendar days strictly before 2026-05-15."""
    raw = pickle.load(open(OUT / "raw.pkl", "rb"))
    hrv = raw["hrv"]; env = raw["env"]; phones = raw["phones"]; steps = raw["steps"]
    env_st = [e[0] for e in env]; ph_st = [p[0] for p in phones]

    d0, d1 = date(2019, 1, 1), date(2026, 5, 14)   # strictly before May 15, 2026 AFib History shift
    days = [d0 + timedelta(i) for i in range((d1 - d0).days + 1)]
    idx = {d: i for i, d in enumerate(days)}

    series = {}
    by = collections.defaultdict(list)
    for h in hrv:
        if 7 <= h["start"].hour < 22 and h["start"].date() <= d1:
            by[h["start"].date()].append(h["sdnn"])
    series["hrv"] = {d: float(np.median(v)) for d, v in by.items() if len(v) >= 2}
    for k, dd in raw["daily_median"].items():
        series[k] = {date.fromisoformat(d): v for d, v in dd.items() if date.fromisoformat(d) <= d1}
    for k, dd in raw["daily_sum"].items():
        series[k] = {date.fromisoformat(d): v for d, v in dd.items() if date.fromisoformat(d) <= d1}
    st_by = collections.defaultdict(float)
    for s0, s1, v in steps:
        if s0.date() <= d1:
            st_by[s0.date()] += v
    series["steps"] = dict(st_by)

    def daily_level(samples, starts, h0, h1, cover):
        out = {}
        for d in days:
            t0 = datetime(d.year, d.month, d.day, h0)
            t1 = datetime(d.year, d.month, d.day) + timedelta(hours=h1)
            v = AN.energy_avg(AN.window(samples, starts, t0, t1), t0, t1, cover)
            if v is not None:
                out[d] = v
        return out

    series["env"] = daily_level(env, env_st, 7, 22, 3600)
    series["phones"] = daily_level(phones, ph_st, 0, 24, 600)
    W = json.load(open(OUT / "shanghai_weather.json"))["daily"]
    for k, name in [("temperature_2m_max", "tmax"), ("relative_humidity_2m_mean", "humidity"),
                    ("sunshine_duration", "sunshine")]:
        series[name] = {date.fromisoformat(t): v for t, v in zip(W["time"], W[k])
                        if v is not None and date.fromisoformat(t) <= d1}

    fam = {
        "hrv": "cardiac", "rhr": "cardiac", "walkHR": "cardiac",
        "spo2": "spo2",
        "walkSpeed": "gait", "stepLen": "gait", "doubleSupport": "gait", "asym": "gait", "stairUp": "gait",
        "steps": "activity", "exercise": "activity", "stand": "activity", "flights": "activity",
        "env": "audio", "phones": "audio",
        "tmax": "weather", "humidity": "weather", "sunshine": "weather",
        "daylight": "light",
    }
    M = list(series)
    RAW = np.full((len(days), len(M)), np.nan)
    for j, k in enumerate(M):
        for d, v in series[k].items():
            if d in idx:
                RAW[idx[d], j] = v
    Z = np.full_like(RAW, np.nan)
    for i in range(1, len(days)):
        w = RAW[max(0, i - 30):i]
        cnt = np.sum(~np.isnan(w), 0)
        with np.errstate(all="ignore"):
            m = np.nanmean(w, 0); sd = np.nanstd(w, 0)
        ok = (cnt >= 7) & (sd > 0) & ~np.isnan(RAW[i])
        Z[i, ok] = (RAW[i, ok] - m[ok]) / sd[ok]
    col = {k: j for j, k in enumerate(M)}
    wd = np.array([d.weekday() for d in days])
    WD = np.stack([(wd == k).astype(float) for k in range(6)], 1)

    scan_metrics = [k for k in fam if k in col and int(np.sum(~np.isnan(Z[:, col[k]]))) >= 300]
    si = col["steps"]
    rng = np.random.default_rng(202612171)

    def shift_p_local(ex, ey, n_perm=1000, min_shift=30):
        r = float(np.corrcoef(ex, ey)[0, 1]); n = len(ex)
        shifts = rng.integers(min_shift, n - min_shift, n_perm)
        a_ = ex - ex.mean(); b_ = ey - ey.mean()
        den = float(np.linalg.norm(a_) * np.linalg.norm(b_))
        cc = np.fft.irfft(np.conj(np.fft.rfft(a_)) * np.fft.rfft(b_), n) / den
        null = cc[shifts]
        return (int(np.sum(np.abs(null) >= abs(r))) + 1) / (n_perm + 1)

    res = []
    for a, b in itertools.permutations(scan_metrics, 2):
        for lag in (0, 1):
            if lag == 0 and a > b:
                continue
            xa2 = Z[:len(days) - lag, col[a]]
            yb2 = Z[lag:, col[b]]
            ctrl = [WD[lag:]]
            if "steps" not in (a, b):
                ctrl.append(Z[lag:, si:si + 1])
            if lag:
                ctrl.append(Z[:len(days) - 1, col[b]:col[b] + 1])
            C = np.column_stack(ctrl)
            okk = ~np.isnan(xa2) & ~np.isnan(yb2) & ~np.isnan(C).any(1)
            n = int(okk.sum())
            if n < 300:
                continue
            r, ex, ey = AN.partial_rank(xa2[okk], yb2[okk], C[okk])
            p = shift_p_local(ex, ey)
            h = n // 2
            r1 = float(np.corrcoef(ex[:h], ey[:h])[0, 1])
            r2 = float(np.corrcoef(ex[h:], ey[h:])[0, 1])
            res.append(dict(
                x=a, y=b, lag=lag, n=n, rho=round(r, 4), p=round(p, 5),
                r1=round(r1, 4), r2=round(r2, 4), same_family=(fam[a] == fam[b]),
            ))
    ps = np.array([x["p"] for x in res]); order = np.argsort(ps); m = len(ps)
    kmax = max([k for k in range(m) if ps[order[k]] <= (k + 1) / m * 0.05], default=-1)
    passed = np.zeros(m, bool); passed[order[:kmax + 1]] = True
    for x, pz in zip(res, passed):
        x["fdr"] = bool(pz)
        x["stable"] = bool(pz and abs(x["rho"]) >= 0.10 and np.sign(x["r1"]) == np.sign(x["r2"])
                           and min(abs(x["r1"]), abs(x["r2"])) >= 0.05)

    stable_cross = [x for x in res if x["stable"] and not x["same_family"]]
    hrv_cross = [x for x in stable_cross if "hrv" in (x["x"], x["y"])]
    key_pairs = {}
    for target in [("rhr", "env", 0), ("walkHR", "env", 0), ("stairUp", "tmax", 0), ("tmax", "stairUp", 1)]:
        for x in res:
            if (x["x"], x["y"], x["lag"]) == target or (target[2] == 0 and (x["y"], x["x"], x["lag"]) == target):
                key_pairs[f"{target[0]}|{target[1]}|lag{target[2]}"] = x
    return dict(
        cutoff_end_date=str(d1),
        n_metrics=len(scan_metrics),
        n_tests=m,
        n_fdr=int(passed.sum()),
        n_stable=int(sum(x["stable"] for x in res)),
        n_stable_within=int(sum(x["stable"] and x["same_family"] for x in res)),
        n_stable_cross=len(stable_cross),
        n_hrv_cross=len(hrv_cross),
        key_unexplained_candidates=key_pairs,
    )


def run_weak_signal_screen_sim(n_reps: int = 200) -> dict:
    """Mixed-truth 19-metric screen with weaker planted signals: 3 each at rho = 0.10, 0.15, 0.20 (9 planted + 486 strict nulls)."""
    rng = np.random.default_rng(202612172)
    base_sim = json.load(open(OUT / "simulation.json"))
    cal_typ = base_sim["coupling_calibration"]["typical"]
    bs, rhos = np.array(cal_typ["b"]), np.array(cal_typ["rho"])
    b_map = {r: float(np.interp(r, rhos, bs)) for r in (0.10, 0.15, 0.20)}
    sc = SN.TYPICAL

    # Disjoint pairs: (1,2), (3,4), (5,6) at 0.20; (7,8), (9,10), (11,12) at 0.15; (13,14), (15,16), (17,18) at 0.10
    pair_specs = [
        (1, 2, 0.20), (3, 4, 0.20), (5, 6, 0.20),
        (7, 8, 0.15), (9, 10, 0.15), (11, 12, 0.15),
        (13, 14, 0.10), (15, 16, 0.10), (17, 18, 0.10),
    ]
    couple = {(a, b): b_map[r] for a, b, r in pair_specs}
    planted_blocks = {}
    tier_by_pair = {}
    for idx_b, (a, b, r) in enumerate(pair_specs):
        planted_blocks[a] = idx_b; planted_blocks[b] = idx_b
        tier_by_pair[(min(a, b), max(a, b))] = r

    recalls = {thr: {0.10: [], 0.15: [], 0.20: [], "all9": []} for thr in (0.05, 0.10, 0.15)}
    fps = {thr: [] for thr in (0.05, 0.10, 0.15)}
    fdps = {thr: [] for thr in (0.05, 0.10, 0.15)}
    fdr_only_recall = {0.10: [], 0.15: [], 0.20: [], "all9": []}
    fdr_only_fp = []
    fdr_only_fdp = []

    for rep in range(n_reps):
        X, wd, _ = SN.person(rng, 2726, 19, sc, couple=couple)
        nm = 19
        Z = np.stack([SN.zscore(X[:, j]) for j in range(nm)], 1)
        WD = SN.wd_dummies(wd)
        n = len(wd)
        tests = []
        for a, b in itertools.permutations(range(nm), 2):
            for lag in (0, 1):
                if lag == 0 and a > b:
                    continue
                xa = Z[:n - lag, a]; yb = Z[lag:, b]; ctrl = [WD[lag:]]
                if 0 not in (a, b):
                    ctrl.append(Z[lag:, 0:1])
                if lag:
                    ctrl.append(Z[:n - 1, b:b + 1])
                C = np.column_stack(ctrl)
                ok = ~np.isnan(xa) & ~np.isnan(yb) & ~np.isnan(C).any(1)
                if ok.sum() < 300:
                    continue
                r, ex, ey = SN.partial_rank(xa[ok], yb[ok], C[ok])
                h = len(ex) // 2
                r1 = float(np.corrcoef(ex[:h], ey[:h])[0, 1])
                r2 = float(np.corrcoef(ex[h:], ey[h:])[0, 1])
                same_block = (a in planted_blocks and b in planted_blocks and planted_blocks[a] == planted_blocks[b])
                true_same_day = bool(same_block and lag == 0)
                strict_null = not same_block
                tier = tier_by_pair.get((min(a, b), max(a, b))) if true_same_day else None
                tests.append(dict(
                    rho=r, p=SN.shift_p(ex, ey), r1=r1, r2=r2,
                    true_same_day=true_same_day, strict_null=strict_null, tier=tier,
                ))
        p = np.array([t["p"] for t in tests])
        fdr = SN.bh(p)
        is_null = np.array([t["strict_null"] for t in tests])
        is_true = np.array([t["true_same_day"] for t in tests])
        tiers = [t["tier"] for t in tests]

        # Shift + BH only
        tot_f = int(fdr.sum())
        fp_f = int((fdr & is_null).sum())
        fdr_only_fp.append(fp_f)
        fdr_only_fdp.append(fp_f / tot_f if tot_f else 0.0)
        fdr_only_recall["all9"].append(float((fdr & is_true).sum()) / 9.0)
        for tr in (0.10, 0.15, 0.20):
            hit = sum(1 for f, ti in zip(fdr, tiers) if f and ti == tr)
            fdr_only_recall[tr].append(hit / 3.0)

        # Effect-size thresholds + split-half
        for thr in (0.05, 0.10, 0.15):
            half_min = min(0.05, thr)
            sel = np.array([
                bool(f and abs(t["rho"]) >= thr and np.sign(t["r1"]) == np.sign(t["r2"])
                     and min(abs(t["r1"]), abs(t["r2"])) >= half_min)
                for t, f in zip(tests, fdr)
            ])
            tot = int(sel.sum())
            fp = int((sel & is_null).sum())
            fps[thr].append(fp)
            fdps[thr].append(fp / tot if tot else 0.0)
            recalls[thr]["all9"].append(float((sel & is_true).sum()) / 9.0)
            for tr in (0.10, 0.15, 0.20):
                hit = sum(1 for s, ti in zip(sel, tiers) if s and ti == tr)
                recalls[thr][tr].append(hit / 3.0)

    def summ(arr):
        a = np.asarray(arr, float)
        return dict(mean=round(float(a.mean()), 4), se=round(float(a.std(ddof=1) / math.sqrt(len(a))), 4))

    out = dict(
        n_reps=n_reps,
        calibrated_b={str(k): round(v, 4) for k, v in b_map.items()},
        shift_bh_only=dict(
            recall_rho010=summ(fdr_only_recall[0.10]),
            recall_rho015=summ(fdr_only_recall[0.15]),
            recall_rho020=summ(fdr_only_recall[0.20]),
            recall_all9=summ(fdr_only_recall["all9"]),
            false_pos=summ(fdr_only_fp),
            realized_fdr=summ(fdr_only_fdp),
        ),
        by_rho_threshold={},
    )
    for thr in (0.05, 0.10, 0.15):
        out["by_rho_threshold"][f"{thr:.2f}"] = dict(
            recall_rho010=summ(recalls[thr][0.10]),
            recall_rho015=summ(recalls[thr][0.15]),
            recall_rho020=summ(recalls[thr][0.20]),
            recall_all9=summ(recalls[thr]["all9"]),
            false_pos=summ(fps[thr]),
            realized_fdr=summ(fdps[thr]),
        )
    return out


def _exact_shift_p(ex: np.ndarray, ey: np.ndarray, min_shift: int = 30) -> tuple[float, int]:
    """Deterministic circular-shift two-sided P value over all admissible shifts (matches analysis.py)."""
    a_ = ex - ex.mean()
    b_ = ey - ey.mean()
    nn = len(a_)
    den = float(np.linalg.norm(a_) * np.linalg.norm(b_))
    cc = np.fft.irfft(np.conj(np.fft.rfft(a_)) * np.fft.rfft(b_), nn) / den
    null = cc[min_shift : nn - min_shift + 1]
    r0 = float(np.dot(a_, b_) / den)
    return (int(np.sum(np.abs(null) >= abs(r0) - 1e-12)) + 1) / (len(null) + 1), len(null)


def run_ranked_covariates_screen() -> dict:
    """Compare default vs rank-transformed continuous covariates across all 459 tests using exhaustive FFT shifts."""
    raw = pickle.load(open(OUT / "raw.pkl", "rb"))
    hrv = raw["hrv"]; env = raw["env"]; phones = raw["phones"]; steps = raw["steps"]
    env_st = [e[0] for e in env]; ph_st = [p[0] for p in phones]

    d0, d1 = date(2019, 1, 1), date(2026, 6, 18)
    days = [d0 + timedelta(i) for i in range((d1 - d0).days + 1)]
    idx = {d: i for i, d in enumerate(days)}

    series = {}
    by = collections.defaultdict(list)
    for h in hrv:
        if 7 <= h["start"].hour < 22 and h["start"].date() <= d1:
            by[h["start"].date()].append(h["sdnn"])
    series["hrv"] = {d: float(np.median(v)) for d, v in by.items() if len(v) >= 2}
    for k, dd in raw["daily_median"].items():
        series[k] = {date.fromisoformat(d): v for d, v in dd.items() if date.fromisoformat(d) <= d1}
    for k, dd in raw["daily_sum"].items():
        series[k] = {date.fromisoformat(d): v for d, v in dd.items() if date.fromisoformat(d) <= d1}
    st_by = collections.defaultdict(float)
    for s0, s1, v in steps:
        if s0.date() <= d1:
            st_by[s0.date()] += v
    series["steps"] = dict(st_by)

    def daily_level(samples, starts, h0, h1, cover):
        out = {}
        for d in days:
            t0 = datetime(d.year, d.month, d.day, h0)
            t1 = datetime(d.year, d.month, d.day) + timedelta(hours=h1)
            v = AN.energy_avg(AN.window(samples, starts, t0, t1), t0, t1, cover)
            if v is not None:
                out[d] = v
        return out

    series["env"] = daily_level(env, env_st, 7, 22, 3600)
    series["phones"] = daily_level(phones, ph_st, 0, 24, 600)
    W = json.load(open(OUT / "shanghai_weather.json"))["daily"]
    for k, name in [("temperature_2m_max", "tmax"), ("relative_humidity_2m_mean", "humidity"),
                    ("sunshine_duration", "sunshine")]:
        series[name] = {date.fromisoformat(t): v for t, v in zip(W["time"], W[k])
                        if v is not None and date.fromisoformat(t) <= d1}

    scan_metrics = [
        "hrv", "rhr", "walkHR", "spo2", "walkSpeed", "stepLen", "doubleSupport", "asym", "stairUp",
        "steps", "exercise", "stand", "flights", "phones", "env", "tmax", "humidity", "sunshine", "daylight",
    ]
    fam = {
        "hrv": "cardiac", "rhr": "cardiac", "walkHR": "cardiac", "spo2": "spo2",
        "walkSpeed": "gait", "stepLen": "gait", "doubleSupport": "gait", "asym": "gait", "stairUp": "gait",
        "steps": "activity", "exercise": "activity", "stand": "activity", "flights": "activity",
        "env": "audio", "phones": "audio", "tmax": "weather", "humidity": "weather", "sunshine": "weather",
        "daylight": "light",
    }
    M = list(series)
    RAW = np.full((len(days), len(M)), np.nan)
    for j, k in enumerate(M):
        for d, v in series[k].items():
            if d in idx:
                RAW[idx[d], j] = v
    Z = np.full_like(RAW, np.nan)
    for i in range(1, len(days)):
        w = RAW[max(0, i - 30):i]
        cnt = np.sum(~np.isnan(w), 0)
        with np.errstate(all="ignore"):
            m = np.nanmean(w, 0); sd = np.nanstd(w, 0)
        ok = (cnt >= 7) & (sd > 0) & ~np.isnan(RAW[i])
        Z[i, ok] = (RAW[i, ok] - m[ok]) / sd[ok]
    col = {k: j for j, k in enumerate(M)}
    wd = np.array([d.weekday() for d in days])
    WD = np.stack([(wd == k).astype(float) for k in range(6)], 1)
    si = col["steps"]

    def _run(rank_cov: bool) -> dict:
        res = []
        for a, b in itertools.permutations(scan_metrics, 2):
            for lag in (0, 1):
                if lag == 0 and scan_metrics.index(a) > scan_metrics.index(b):
                    continue
                xa2 = Z[:len(days) - lag, col[a]]
                yb2 = Z[lag:, col[b]]
                ctrl = [WD[lag:]]
                if "steps" not in (a, b):
                    ctrl.append(Z[lag:, si:si + 1])
                if lag:
                    ctrl.append(Z[:len(days) - 1, col[b]:col[b] + 1])
                C = np.column_stack(ctrl)
                okk = ~np.isnan(xa2) & ~np.isnan(yb2) & ~np.isnan(C).any(1)
                n = int(okk.sum())
                if n < 300:
                    continue
                Cc = C[okk]
                if rank_cov:
                    Cc = Cc.copy()
                    for jj in range(6, Cc.shape[1]):
                        Cc[:, jj] = rankdata(Cc[:, jj])
                r, ex, ey = AN.partial_rank(xa2[okk], yb2[okk], Cc)
                p, n_shifts = _exact_shift_p(ex, ey)
                h = n // 2
                r1 = float(np.corrcoef(ex[:h], ey[:h])[0, 1])
                r2 = float(np.corrcoef(ex[h:], ey[h:])[0, 1])
                res.append(dict(
                    x=a, y=b, lag=lag, n=n, rho=round(r, 4), p=round(p, 6), n_shifts=n_shifts,
                    r1=round(r1, 4), r2=round(r2, 4), same_family=(fam[a] == fam[b]),
                ))
        ps = np.array([x["p"] for x in res]); order = np.argsort(ps); m = len(ps)
        kmax = max([k for k in range(m) if ps[order[k]] <= (k + 1) / m * 0.05], default=-1)
        passed = np.zeros(m, bool); passed[order[:kmax + 1]] = True
        for x, pz in zip(res, passed):
            x["fdr"] = bool(pz)
            x["stable"] = bool(pz and abs(x["rho"]) >= 0.10 and np.sign(x["r1"]) == np.sign(x["r2"])
                               and min(abs(x["r1"]), abs(x["r2"])) >= 0.05)
        stable_all = [x for x in res if x["stable"]]
        stable_cross = [x for x in stable_all if not x["same_family"]]
        hrv_cross = [x for x in stable_cross if "hrv" in (x["x"], x["y"])]
        key_pairs = {}
        for target in [("rhr", "env", 0), ("walkHR", "env", 0), ("stairUp", "tmax", 0), ("tmax", "stairUp", 1), ("walkSpeed", "stand", 0)]:
            for x in res:
                if (x["x"], x["y"], x["lag"]) == target or (target[2] == 0 and (x["y"], x["x"], x["lag"]) == target):
                    key_pairs[f"{target[0]}|{target[1]}|lag{target[2]}"] = x
        return dict(
            method="exhaustive_fft_shifts",
            n_tests=m,
            n_fdr=int(passed.sum()),
            n_stable=len(stable_all),
            n_stable_within=int(sum(x["same_family"] for x in stable_all)),
            n_stable_cross=len(stable_cross),
            n_hrv_cross=len(hrv_cross),
            key_pairs=key_pairs,
            stable_keys=sorted(f"{x['x']}|{x['y']}|lag{x['lag']}" for x in stable_all),
        )

    sz = Z[:, si][~np.isnan(Z[:, si])]
    a_res = _run(rank_cov=False)
    b_res = _run(rank_cov=True)
    sa, sb = set(a_res["stable_keys"]), set(b_res["stable_keys"])
    return dict(
        step_z_skewness=round(float(skew(sz)), 3),
        default=a_res,
        ranked_covariates=b_res,
        stable_overlap=len(sa & sb),
        only_default=sorted(sa - sb),
        only_ranked=sorted(sb - sa),
    )


def main():
    t0 = time.perf_counter()
    pre_afib = run_pre_afib_screen()
    print("PRE-AFIB:", json.dumps(pre_afib, indent=2))
    ranked_cov = run_ranked_covariates_screen()
    print("RANKED-COV:", json.dumps({k: v for k, v in ranked_cov.items() if k != "default" and k != "ranked_covariates"}, indent=2))
    weak_sim = run_weak_signal_screen_sim(n_reps=200)
    print("WEAK-SIGNAL SIM:", json.dumps(weak_sim, indent=2))
    out = dict(
        pre_afib_screen=pre_afib,
        ranked_covariates_screen=ranked_cov,
        weak_signal_mixed_screen=weak_sim,
        elapsed_s=round(time.perf_counter() - t0, 1),
    )
    (OUT / "sensitivity_checks.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {OUT / 'sensitivity_checks.json'} in {out['elapsed_s']} s")


if __name__ == "__main__":
    main()
