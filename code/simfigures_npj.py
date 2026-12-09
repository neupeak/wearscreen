"""Upgraded 4-panel simulation figure for npj Digital Medicine submission.
Usage: python3 code/simfigures_npj.py output  (reads output/simulation_npj.json)
Writes output/fig8_simulation_npj.png and .pdf (leaves fig8_simulation.* untouched for JMIR).
"""
import sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1]
S = json.load(open(f"{OUT}/simulation_npj.json"))

BLUE, ORANGE, AQUA, PURPLE, GOLD, RED = "#2a78d6", "#eb6834", "#1baf7a", "#7a5195", "#d49b1a", "#c94a4a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8.3, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.facecolor": "white", "axes.titlesize": 9, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "legend.frameon": False, "lines.linewidth": 1.9,
})

fig, ax = plt.subplots(2, 2, figsize=(7.6, 5.8))

# (a) Single-test Type I error across 7 methods (including econometric baselines)
A = S['A_type1_extended']
scen = list(A)
meth = [
    ('naive_pearson_raw',        'Raw values, Pearson',              MUTED),
    ('app_median_split_welch',   'Raw median split, Welch t',        RED),
    ('linear_detrend_partial_t', 'Linear detrend + covariates',      GOLD),
    ('ar1_prewhiten_partial_t',  'AR(1) pre-whiten + covariates',    PURPLE),
    ('first_diff_partial_t',     'First-difference + covariates',    ORANGE),
    ('z_partial_hac',            '30-day z + covariates, HAC SE',    AQUA),
    ('z_partial_shift (ours)',   '30-day z + covariates + shift',    BLUE),
]
labels = ['White\nnoise', 'Auto-\ncorrelated', 'Drift +\ndevices', '+ steps\nconfounder']
w = 0.118
x = np.arange(len(scen))
for k, (key, lab, c) in enumerate(meth):
    v = [A[s]['fpr'][key] for s in scen]
    ax[0, 0].bar(x + (k - 3) * w, v, w * 0.94, color=c, label=lab)
ax[0, 0].axhline(0.05, color=INK, lw=0.9, ls='--')
ax[0, 0].set_xticks(x, labels)
ax[0, 0].set_ylabel('False-positive rate (α = 0.05)')
ax[0, 0].set_ylim(0, 1.12)
ax[0, 0].set_yticks([0, 0.2, 0.4, 0.6, 0.8])
ax[0, 0].legend(fontsize=5.6, loc='upper left', ncol=2, columnspacing=0.8, handlelength=1.4, frameon=True, facecolor='white', edgecolor='none', framealpha=0.95)
ax[0, 0].set_title('a  Single test, no true association', loc='left')

# (b) Mixed-truth 19-metric screen (9 planted true pairs + 486 strict nulls)
Bmix = S['B_screen_mixed']
M = Bmix['rules']
n_true = int(Bmix['n_planted'])
n_null = int(Bmix['n_strict_null'])
rules_b = [
    ('naive_bh',       'Raw\n+ FDR'),
    ('app_median_d20', 'Median\nsplit'),
    ('app_top10_raw',  'Top-10\nraw'),
    ('shift_bh',       'Shift\n+ FDR'),
    ('full_screen',    'Full\nscreen'),
]
xb = np.arange(len(rules_b))
tps = [M[k]['true_pos']['mean'] for k, _ in rules_b]
fps = [M[k]['false_pos']['mean'] for k, _ in rules_b]
ax[0, 1].bar(xb - 0.17, tps, 0.32, color=BLUE, label=f'True positives (of {n_true} planted)')
ax[0, 1].bar(xb + 0.17, fps, 0.32, color=ORANGE, label=f'False positives (of {n_null} null)')
ax[0, 1].set_yscale('symlog', linthresh=10, linscale=0.8)
ax[0, 1].set_yticks([0, 2, 5, 9, 30, 100, 400], ['0', '2', '5', '9', '30', '100', '400'])
ax[0, 1].set_ylim(0, 1250)
for i, (tp, fp) in enumerate(zip(tps, fps)):
    ax[0, 1].text(i - 0.17, tp + (0.6 if tp < 10 else tp * 0.12), f"{tp:.1f}", ha='center', va='bottom', fontsize=6.2, color=BLUE, fontweight='bold')
    fp_r = round(fp + 1e-9, 2)  # round half up (0.595 -> 0.60) to match text
    lbl_fp = f"{fp_r:.2f}" if fp < 1 else (f"{fp:.1f}" if fp < 10 else f"{fp:.0f}")
    ax[0, 1].text(i + 0.17, fp + (0.45 if fp < 10 else fp * 0.16), lbl_fp, ha='center', va='bottom', fontsize=6.2, color=INK2)
fdp_top = 100 * M['app_top10_raw']['fdp']['mean']
fdp_bh = 100 * M['shift_bh']['fdp']['mean']
fdp_fs = 100 * M['full_screen']['fdp']['mean']
ax[0, 1].text(0.98, 0.72, f"Realized FDR:\nTop-10 raw: {fdp_top:.0f}%\nShift + FDR: {fdp_bh:.1f}%\nFull screen: {fdp_fs:.1f}%",
              transform=ax[0, 1].transAxes, ha='right', va='top', fontsize=6.1, color=INK2,
              bbox=dict(boxstyle='round,pad=0.23', facecolor='#f7f7f5', edgecolor='none'))
ax[0, 1].set_xticks(xb, [l for _, l in rules_b], fontsize=7.0)
ax[0, 1].set_ylabel('Associations declared per record')
ax[0, 1].legend(fontsize=6.3, loc='upper right', frameon=True, facecolor='white', edgecolor='none', framealpha=0.92)
ax[0, 1].set_title(f'b  19-metric screen ({n_true} true + {n_null} null)', loc='left')

# (c) Single-person power by eligible days + comparison with first-differencing
C = S['C_power_length_typical_wear']['results']
Ccmp = S['C_power_comparison_rho20']['results']
Ls = list(C)
xd = [C[L]['eligible_days_median'] for L in Ls]
for rho, c in [('0.10', MUTED), ('0.15', GOLD), ('0.20', BLUE), ('0.30', AQUA)]:
    ax[1, 0].plot(xd, [C[L]['by_rho'][rho]['power_single'] for L in Ls], marker='o', ms=3, color=c, label=f"30-day z, ρ = {rho}")
ax[1, 0].plot(xd, [Ccmp[L]['power_first_diff_shift'] for L in Ls], marker='s', ms=2.8, color=ORANGE, lw=1.4, ls='-.', label='First-diff, ρ = 0.20')
ax[1, 0].plot(xd, [C[L]['by_rho']['0.20']['power_screen'] for L in Ls], marker='o', ms=2.5, color=BLUE, lw=1.2, ls='--', label='Full screen, ρ = 0.20')
ax[1, 0].axhline(0.8, xmin=0.45, color=MUTED, lw=0.8, ls='--')
ax[1, 0].axvline(180, color=MUTED, lw=0.8)
ax[1, 0].set_xscale('log')
ax[1, 0].set_xticks([40, 60, 120, 180, 360, 600], ['40', '60', '120', '180', '360', '600'])
ax[1, 0].set_xlabel('Analysable days per participant (typical wear)')
ax[1, 0].set_ylabel('Power (one participant, p < 0.05)')
ax[1, 0].set_ylim(0, 1.40)
ax[1, 0].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax[1, 0].legend(fontsize=5.8, loc='upper left', ncol=2, frameon=True, facecolor='white', edgecolor='none', framealpha=0.95)
ax[1, 0].set_title('c  Single-person power by record length', loc='left')

# (d) Pooled power by number of participants
D = S['D_power_pooled']['results']
ks = [3, 5, 8, 10, 15, 20, 30]
for mu, tau, c, ls in [(0.10, 0.00, ORANGE, '-'), (0.10, 0.10, ORANGE, '--'), (0.15, 0.00, BLUE, '-'), (0.15, 0.10, BLUE, '--')]:
    ax[1, 1].plot(ks, [D[f'L365_mu{mu:.2f}_tau{tau:.2f}_k{k}']['p025'] for k in ks], marker='o', ms=3, color=c, ls=ls,
                  label=f"ρ = {mu:.2f}, τ = {tau:.2f}")
ax[1, 1].plot(ks, [D[f'L365_mu0.00_tau0.00_k{k}']['p025'] for k in ks], color=INK, lw=0.9, ls=':', label='ρ = 0, τ = 0.00 (false +)')
ax[1, 1].plot(ks, [D[f'L365_mu0.00_tau0.10_k{k}']['p025'] for k in ks], color=INK, lw=0.9, ls='-.', label='ρ = 0, τ = 0.10 (false +)')
ax[1, 1].axhline(0.025, color=MUTED, lw=0.6)
ax[1, 1].axhline(0.8, color=MUTED, lw=0.8, ls='--')
ax[1, 1].set_xlabel('Participants (each ≈ 1 year of typical wear)')
ax[1, 1].set_ylabel('Power (pooled, one-sided p < 0.025)')
ax[1, 1].set_ylim(0, 1.03)
ax[1, 1].legend(fontsize=6.3, loc='lower right', frameon=True, facecolor='white', edgecolor='none', framealpha=0.95)
ax[1, 1].set_title('d  Multi-participant pooled power', loc='left')

fig.tight_layout()
fig.savefig(f"{OUT}/fig8_simulation_npj.png", dpi=300, bbox_inches="tight")
fig.savefig(f"{OUT}/fig8_simulation_npj.pdf", bbox_inches="tight")
print("wrote fig8_simulation_npj.png/.pdf")
