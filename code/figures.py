"""Figures for the manuscript. Usage: python figures.py <outdir>  (reads results.json + figdata.pkl)"""
import sys, json, pickle, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = sys.argv[1]
R = json.load(open(f"{OUT}/results.json")); F = pickle.load(open(f"{OUT}/figdata.pkl", "rb"))

# Validated palette (dataviz reference, light mode, all-pairs pass for 3 slots); gray for recessive marks.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "figure.facecolor": "white", "axes.facecolor": "white", "axes.titlesize": 9, "axes.titleweight": "bold",
                     "axes.titlecolor": INK, "legend.frameon": False, "lines.linewidth": 2})


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=300, bbox_inches="tight"); fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight"); plt.close(fig)


def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def rounded_bars(ax, x, h, color, width=0.62, err=None):
    for xi, hi in zip(x, h):
        ax.add_patch(FancyBboxPatch((xi - width / 2, 0), width, hi, boxstyle="round,pad=0,rounding_size=0.04",
                                    mutation_aspect=1 / 60, linewidth=0, facecolor=color))
    if err is not None:
        ax.errorbar(x, h, yerr=err, fmt="none", ecolor=INK2, elinewidth=0.9, capsize=2)


# ------------------------------------------------------------------ Fig 1: pipeline
fig, ax = plt.subplots(figsize=(7.4, 1.7)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0.25, 1.85)
steps = ["Daily\naggregates\n(19 metrics)", "Within-person\nz vs prior\n30 days", "Rank partial\ncorrelation\n(weekday, steps)",
         "Circular-shift\nnull\n(1000 shifts)", "FDR 5%,\nsplit-half,\n|ρ| ≥ 0.10", "Classify\ncross-domain\nsurvivors"]
s = R['scan']
counts = [None, None, f"{s['n_tests']} tests", None, f"{s['n_stable']} survive", f"{s['n_stable_cross']} cross-domain"]
for i, (t, c) in enumerate(zip(steps, counts)):
    x = 0.1 + i * 1.65
    ax.add_patch(FancyBboxPatch((x, 0.75), 1.45, 1.0, boxstyle="round,pad=0.02,rounding_size=0.08", facecolor="#f3f2ee", edgecolor=MUTED, linewidth=0.8))
    ax.text(x + 0.725, 1.25, t, ha="center", va="center", fontsize=6.9, color=INK, linespacing=1.15)
    if c: ax.text(x + 0.725, 0.5, c, ha="center", va="center", fontsize=7.4, color=BLUE, fontweight="bold")
    if i < len(steps) - 1: ax.annotate("", (x + 1.62, 1.25), (x + 1.47, 1.25), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9))
save(fig, "fig1_pipeline")

# ------------------------------------------------------------------ Fig 2: measurement conditions
C = F['conditions']; rc = R['conditions']
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3))
pre = np.clip(C['pre5'], 0, 400); axs[0].hist(pre, bins=np.arange(0, 420, 20), color=BLUE, rwidth=0.85)
axs[0].set_xlabel("Steps in prior 5 min"); axs[0].set_ylabel("Readings")
axs[0].set_title("a  Activity before reading", loc="left")
axs[0].text(0.97, 0.9, f"median {rc['steps_prior5min']['median']:.0f}\n{100*rc['steps_prior5min']['share_lt20']:.0f}% < 20 steps", transform=axs[0].transAxes, ha="right", va="top", color=INK2, fontsize=7.5)
d = np.clip(C['dhr'], -20, 50); axs[1].hist(d, bins=np.arange(-20, 52, 2), color=BLUE, rwidth=0.85)
axs[1].axvline(0, color=INK2, lw=0.8, ls="--"); axs[1].set_xlabel("HR during reading − resting HR (bpm)")
axs[1].set_title("b  Heart rate during reading", loc="left")
axs[1].text(0.97, 0.9, f"median {rc['hr_minus_resting_bpm']['median']:+.1f} bpm", transform=axs[1].transAxes, ha="right", va="top", color=INK2, fontsize=7.5)
cnt = np.bincount(C['hours'], minlength=24); axs[2].bar(np.arange(24), cnt, color=BLUE, width=0.8)
axs[2].set_xlabel("Hour of day"); axs[2].set_xticks([0, 6, 12, 18, 23]); axs[2].set_title("c  When readings occur", loc="left")
fig.tight_layout(); save(fig, "fig2_conditions")

# ------------------------------------------------------------------ Fig 3: weather groups vs null
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.2), sharey=True)
labels = {"tmax_ge_33": "Max temp ≥ 33 °C", "colder_5_than_prior30": "≥ 5 °C colder than prior 30 d", "hot30_humid70": "≥ 30 °C and humidity ≥ 70%"}
for ax, (g, lab) in zip(axs, labels.items()):
    w = F['weather'][g]; r = R['weather_groups'][g]
    ax.hist(w['null'], bins=30, color="#c9c8c3", rwidth=0.9)
    ax.axvspan(r['null_lo'], r['null_hi'], color="#eeede9", zorder=0)
    ax.axvline(w['obs'], color=BLUE, lw=2)
    ax.set_title(lab, loc="left", fontsize=8)
    ax.text(0.03, 0.92, f"observed {r['hrv_pct']:+.1f}%\n(n={r['n']} d, p={r['p']:.2f})", transform=ax.transAxes, va="top", fontsize=7.3, color=INK2)
axs[0].set_ylabel("Shifted-null count")
fig.supxlabel("Mean daytime HRV on those days, relative to own 30-day baseline (%)", fontsize=8.5, color=INK2)
fig.tight_layout(); save(fig, "fig3_weather_null")

# ------------------------------------------------------------------ Fig 4: reading-level context
X = F['context']; ctx = R['reading_context']; tight = X['tight']; quart = X['quart']; st = X['steps']
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
h = []; e = []
for k in range(4):
    m = quart == k; p = tight[m].mean(); lo, hi = wilson(tight[m].sum(), m.sum()); h.append(p); e.append([p - lo, hi - p])
rounded_bars(axs[0], np.arange(4), h, BLUE, err=np.array(e).T)
cuts = ctx['noise_cuts']
axs[0].set_xticks(range(4)); axs[0].set_xticklabels([f"<{cuts[0]:.0f}", f"{cuts[0]:.0f}–{cuts[1]:.0f}", f"{cuts[1]:.0f}–{cuts[2]:.0f}", f"≥{cuts[2]:.0f}"])
axs[0].set_xlabel("Noise in prior 60 min (dBA)"); axs[0].set_ylabel("Share of readings classified low")
axs[0].set_title("a  By prior noise", loc="left")
bins = [(0, 300), (300, 1000), (1000, 2000), (2000, 1e9)]; h = []; e = []
for a, b in bins:
    m = (st >= a) & (st < b); p = tight[m].mean(); lo, hi = wilson(tight[m].sum(), m.sum()); h.append(p); e.append([p - lo, hi - p])
rounded_bars(axs[1], np.arange(4), h, ORANGE, err=np.array(e).T)
axs[1].set_xticks(range(4)); axs[1].set_xticklabels(["<300", "300–\n999", "1000–\n1999", "≥2000"])
axs[1].set_xlabel("Steps in prior 60 min"); axs[1].set_title("b  By prior walking", loc="left")
# panel c: every step stratum by noise quartile (cells with fewer than 20 readings are not drawn)
shades = ["#c6dcf5", "#8fbbec", "#5b9ae2", BLUE]; strata_c = [(0, 300, "<300"), (300, 1000, "300–999"), (1000, 1e9, "≥1000")]; wc = 0.19
for i, (a, b, lab) in enumerate(strata_c):
    for k in range(4):
        m = (st >= a) & (st < b) & (quart == k)
        if m.sum() < 20: continue
        pk = tight[m].mean(); lo, hi = wilson(tight[m].sum(), m.sum()); xk = i + (k - 1.5) * wc
        rounded_bars(axs[2], [xk], [pk], shades[k], width=wc * 0.92, err=np.array([[pk - lo], [hi - pk]]))
for k, lab in enumerate(["quietest quartile", "2nd", "3rd", "loudest quartile"]):
    axs[2].bar([0], [0], color=shades[k], label=lab)
axs[2].legend(fontsize=6, loc="upper left", ncol=2, handlelength=1, columnspacing=0.8)
axs[2].set_xticks(range(3)); axs[2].set_xticklabels([x[2] for x in strata_c]); axs[2].set_xlabel("Steps in prior 60 min")
axs[2].set_title("c  Noise within step strata", loc="left")
for ax in axs: ax.set_xlim(-0.6, len(ax.get_xticks()) - 0.4); ax.set_ylim(0, 0.66); ax.grid(axis="x", visible=False)
axs[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
fig.tight_layout(); save(fig, "fig4_reading_context")

# ------------------------------------------------------------------ Fig 5: noise -> resting HR
N = F['noise_rhr']; nr = R['noise_rhr']
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1.25, 1]))
sz = N['steps_z']; qs = np.quantile(sz, [1 / 3, 2 / 3])
for lab, m, col in [("fewer steps than usual", sz < qs[0], BLUE), ("about usual", (sz >= qs[0]) & (sz < qs[1]), ORANGE), ("more steps than usual", sz >= qs[1], AQUA)]:
    x = N['env_z'][m]; y = N['rhr_dev'][m]; qq = np.quantile(x, np.linspace(0, 1, 6))
    cx, cy, ce = [], [], []
    for a, b in zip(qq[:-1], qq[1:]):
        mm = (x >= a) & (x <= b); cx.append(np.mean(x[mm])); cy.append(np.nanmean(y[mm])); ce.append(np.nanstd(y[mm]) / math.sqrt(mm.sum()))
    axs[0].errorbar(cx, cy, yerr=ce, color=col, marker="o", ms=4.5, lw=2, capsize=0, elinewidth=0.9, mec="white", mew=0.8)
    axs[0].plot([], [], color=col, marker="o", ms=4.5, label=lab)
axs[0].axhline(0, color=MUTED, lw=0.8)
axs[0].set_xlabel("Daytime noise, within-person z (quintile means)"); axs[0].set_ylabel("Resting HR vs prior 30 days (bpm)")
axs[0].set_title("a  Noise and resting HR within step terciles", loc="left"); axs[0].set_xlim(-2, 2.3)
axs[0].legend(fontsize=7, loc="upper left", title="Steps that day", title_fontsize=7)
ends = ['2022-06-30', '2022-12-31', '2023-06-30', '2023-12-31', '2024-06-30', '2026-06-18']
for j, (L, col, off) in enumerate([(90, ORANGE, -0.12), (180, BLUE, 0.12)]):
    for i, e in enumerate(ends):
        w = nr['windows_rhr'][f"{e}_{L}"]
        if 'rho' not in w: continue
        filled = w['p'] < 0.05
        axs[1].plot(i + off, w['rho'], "o", ms=6, color=col, mfc=col if filled else "white", mew=1.6)
axs[1].axhline(0, color=MUTED, lw=0.8)
axs[1].set_xticks(range(len(ends))); axs[1].set_xticklabels([e[:7] for e in ends], rotation=35, ha="right")
axs[1].set_ylabel("Partial ρ (noise, resting HR)"); axs[1].set_title("b  Window length", loc="left")
axs[1].plot([], [], "o", color=BLUE, label="180-day window"); axs[1].plot([], [], "o", color=ORANGE, label="90-day window")
axs[1].plot([], [], "o", color=INK2, mfc="white", label="open = p ≥ 0.05"); axs[1].legend(fontsize=7, loc="lower left")
fig.tight_layout(); save(fig, "fig5_noise_rhr")

# ------------------------------------------------------------------ Fig 6: all-pairs scan (split-half agreement)
def category(x):
    a, b, lag = x['x'], x['y'], x['lag']
    pair = {a, b}
    if x['same_family']: return "within"
    if 'exercise' in pair and pair & {'walkSpeed', 'stepLen', 'doubleSupport', 'walkHR', 'stairUp'}: return "definitional"
    if pair & {'env', 'phones'} and pair & {'steps', 'stand', 'walkSpeed', 'stepLen'}: return "contextual"
    if pair in ({'env', 'rhr'}, {'env', 'walkHR'}, {'tmax', 'stairUp'}): return "unexplained"
    return "weak"
fig, ax = plt.subplots(figsize=(4.2, 3.9))
res = F['scan']
rest = [x for x in res if not x['stable']]
ax.scatter([x['r1'] for x in rest], [x['r2'] for x in rest], s=9, color="#d8d7d2", linewidths=0, label=f"not surviving (n={len(rest)})")
style = {"within": ("#8a8984", "same domain"), "definitional": (ORANGE, "definitional"), "contextual": (AQUA, "contextual co-occurrence"),
         "weak": ("#b9b8b2", "weak"), "unexplained": (BLUE, "unexplained")}
for cat, (col, lab) in style.items():
    pts = [x for x in res if x['stable'] and category(x) == cat]
    if pts:
        ax.scatter([x['r1'] for x in pts], [x['r2'] for x in pts], s=26, color=col, edgecolors="white",
                   linewidths=0.8, label=f"{lab} (n={len(pts)})", zorder=4 if cat == "unexplained" else 3)
ann_pos = {
    ('rhr', 'env', 0): ((0.17, 0.50), "center", "noise ↔ resting HR"),
    ('walkHR', 'env', 0): ((0.36, 0.02), "left", "noise ↔ walking HR"),
    ('stairUp', 'tmax', 0): ((-0.32, -0.40), "right", "heat ↔ stair speed"),
    ('tmax', 'stairUp', 1): ((0.02, -0.46), "left", "heat → next-day stair speed"),
}
for x in res:
    if x['stable'] and category(x) == "unexplained":
        key = (x['x'], x['y'], x['lag'])
        (tx, ty), ha, lab = ann_pos.get(key, ((x['r1'] + 0.15, x['r2'] - 0.10), "left", f"{x['x']}→{x['y']}"))
        ax.annotate(lab, (x['r1'], x['r2']), xytext=(tx, ty), textcoords="data", fontsize=6.6, color=INK, ha=ha, va="center",
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.65, shrinkA=2, shrinkB=4))
lim = 0.95; ax.plot([-lim, lim], [-lim, lim], color=MUTED, lw=0.7, ls="--"); ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
ax.set_xlabel("Partial ρ, first half of days"); ax.set_ylabel("Partial ρ, second half of days")
ax.set_title(f"{R['scan']['n_tests']} tests: split-half agreement", loc="left"); ax.legend(fontsize=6.6, loc="upper left")
fig.tight_layout(); save(fig, "fig6_scan")

# ------------------------------------------------------------------ Fig 7: long-horizon change
mon = R['long_horizon']['monthly']
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4))
def series(k):
    """Monthly medians with NaN inserted at gaps > 1 month, so missing periods are not bridged."""
    import datetime as dt
    ks = sorted(mon[k]); xs, ys = [], []
    for i, m in enumerate(ks):
        y, mo = int(m[:4]), int(m[5:])
        if i and (y * 12 + mo) - (int(ks[i - 1][:4]) * 12 + int(ks[i - 1][5:])) > 1:
            xs.append(dt.date(y, mo, 1)); ys.append(np.nan)
        xs.append(dt.date(y, mo, 15)); ys.append(mon[k][m])
    return xs, ys
for k, col, lab in [('rhr', BLUE, 'resting HR'), ('walkHR', ORANGE, 'walking HR')]:
    x, y = series(k); axs[0].plot(x, y, color=col, lw=1.6, marker="o", ms=2.5); axs[0].text(x[-1], y[-1], "  " + lab, color=INK2, fontsize=7, va="center")
axs[0].set_ylabel("Monthly median (bpm)"); axs[0].set_title("a  Heart rate", loc="left")
x, y = series('hrv'); axs[1].plot(x, y, color=AQUA, lw=1.6, marker="o", ms=2.5); axs[1].set_ylabel("Monthly median daytime SDNN (ms)")
axs[1].set_title("b  Daytime HRV", loc="left")
import datetime as dt
for ax in axs:
    for d, lab in [(dt.date(2021, 10, 30), "device change"), (dt.date(2026, 1, 5), "device change")]:
        ax.axvline(d, color=MUTED, lw=0.7, ls=":")
    ax.axvspan(dt.date(2026, 3, 1), dt.date(2026, 6, 18), color="#eaf2fc", zorder=0)
fig.autofmt_xdate(); fig.tight_layout(); save(fig, "fig7_long_horizon")
print("figures written")
