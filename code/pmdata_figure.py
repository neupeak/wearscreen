"""Figure for the PMData replication. Usage: python pmdata_figure.py <outdir>  (reads pmdata_results.json)"""
import sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1]
R = json.load(open(f"{OUT}/pmdata_results.json"))
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "figure.facecolor": "white", "axes.facecolor": "white", "axes.titlesize": 9, "axes.titleweight": "bold",
                     "axes.titlecolor": INK, "legend.frameon": False})
S, N = R['screen'], R['naive']; c = S['categories']
fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.6), gridspec_kw=dict(width_ratios=[1, 1.2]))

labels = ['Tests (pairs × lags)', 'Raw values pooled, p < 0.05', 'Screen: pass FDR', 'Screen: stable', '  of which cross-domain',
          '    definitional / contextual', '    other cross-domain']
vals = [S['n_tests'], N['pooled_raw_p05'], S['n_fdr'], S['n_stable'], S['n_cross'], c.get('definitional', 0) + c.get('contextual', 0), c.get('other_cross', 0)]
cols = [MUTED, MUTED, BLUE, BLUE, BLUE, ORANGE, AQUA]
y = np.arange(len(vals))[::-1]
ax[0].barh(y, vals, color=cols, height=0.65)
for yi, v in zip(y, vals): ax[0].text(v + 8, yi, str(v), va='center', fontsize=7.5, color=INK2)
ax[0].set_yticks(y, labels, fontsize=7.5); ax[0].set_xlabel('Number of tests'); ax[0].set_xlim(0, 660)
ax[0].grid(axis='y', visible=False)
ax[0].set_title('a  PMData: 16 people, about 150 days each', loc='left')

pick = [('alcohol', 'rhr', 1, 'Alcohol → next-day resting HR*'), ('load', 'rhr', 1, 'Training load → next-day resting HR'),
        ('exercise', 'rhr', 1, 'Active minutes → next-day resting HR'), ('fluid', 'rhr', 1, 'Fluid intake → next-day resting HR'),
        ('load', 'soreness', 1, 'Training load → next-day soreness score*'), ('sleep_dur', 'sleep_quality', 0, 'Device sleep ↔ rated sleep quality'),
        ('sleep_dur', 'sleep_h_self', 0, 'Device ↔ self-reported sleep length*')]
st = {(t['x'], t['y'], t['lag']): t for t in S['stable']}
for i, (x, y, lag, lab) in enumerate(pick[::-1]):
    t = st.get((x, y, lag))
    if not t: continue
    pp = np.array(t['per_participant'])
    ax[1].scatter(pp, np.full(len(pp), i) + np.random.default_rng(i).uniform(-0.18, 0.18, len(pp)), s=7, color=MUTED, alpha=0.65, lw=0)
    ax[1].scatter([t['rho_half1'], t['rho_half2']], [i, i], marker='D', s=14, facecolors='white', edgecolors=ORANGE, linewidths=1.0, zorder=3)
    ax[1].scatter([t['rho']], [i], s=30, color=BLUE, zorder=4)
    ax[1].text(1.12, i, f"k={t['k']}", fontsize=6.5, color=INK2, va='center', ha='left')
ax[1].scatter([], [], s=26, color=BLUE, label='pooled')
ax[1].scatter([], [], marker='D', s=14, facecolors='white', edgecolors=ORANGE, linewidths=1.0, label='split halves')
ax[1].scatter([], [], s=10, color=MUTED, alpha=0.7, label='participants')
ax[1].legend(fontsize=6.5, loc=(0.42, 0.27), frameon=True, facecolor='white', edgecolor='none', framealpha=0.9, handletextpad=0.3)
ax[1].axvline(0, color=INK, lw=0.8)
ax[1].set_yticks(range(len(pick)), [p[3] for p in pick[::-1]], fontsize=7)
ax[1].set_xlabel('Within-person rank partial ρ'); ax[1].set_xlim(-0.6, 1.3); ax[1].set_xticks([-0.5, 0, 0.5, 1.0])
ax[1].set_title('b  Selected associations (* prespecified control)', loc='left')
fig.tight_layout()
fig.savefig(f"{OUT}/fig9_pmdata.png", dpi=300, bbox_inches="tight"); fig.savefig(f"{OUT}/fig9_pmdata.pdf", bbox_inches="tight")
