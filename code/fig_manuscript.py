"""Generate updated & new figures for the JMIR mHealth and uHealth Original Paper submission.

Usage (from doc/paper):
    python3 code/fig_manuscript.py output

Produces (300 dpi PNG + vector Type-42 Arial PDF):
  1. output/fig1_overview_jmir.*       — Updated 2-tier overview reflecting dual-cohort N=87 & LMM/MNAR extensions
  2. output/fig5_simulation_jmir.*     — 4-panel ADEMP simulation benchmark (American English + JMIR P-style)
  3. output/fig6_dual_cohort_jmir.*    — 3-panel dual-cohort cross-device validation (PMData N=16 + LifeSnaps N=71)
  4. output/figS4_sim_extensions_jmir.* — 3-panel Multimedia Appendix figure (LMM vs wearscreen, MNAR, Window sweep)
"""
from __future__ import annotations

import json
import pickle
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = sys.argv[1] if len(sys.argv) > 1 else "output"
R = json.load(open(f"{OUT}/results.json"))
S = json.load(open(f"{OUT}/simulation_benchmark.json"))
SE = json.load(open(f"{OUT}/simulation_extensions.json"))
PM = json.load(open(f"{OUT}/pmdata_results.json"))
LS = json.load(open(f"{OUT}/lifesnaps_results.json"))

BLUE, ORANGE, AQUA, PURPLE, GOLD, RED = "#2a78d6", "#eb6834", "#1baf7a", "#7a5195", "#d49b1a", "#c94a4a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#4a4946", "#8a8984", "#e4e3df"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8.0,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "legend.frameon": False,
})


def save_both(fig, stem):
    fig.savefig(f"{OUT}/{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{OUT}/{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {stem}.png/.pdf")


# ==============================================================================
# 1. Figure 1: Overview & Six-Step wearscreen Pipeline (JMIR edition)
# ==============================================================================
def make_fig1():
    fig = plt.figure(figsize=(9.5, 5.85))
    gs = fig.add_gridspec(
        2, 4,
        height_ratios=[1.12, 1.22],
        width_ratios=[1.02, 1.08, 0.98, 1.18],
        hspace=0.40, wspace=0.38,
        left=0.045, right=0.988, top=0.945, bottom=0.035,
    )

    # Panel A: Drift & device jumps
    ax_a = fig.add_subplot(gs[0, 0])
    rng = np.random.default_rng(42)
    t = np.linspace(0, 24, 180)
    season = 0.52 * np.sin(2 * np.pi * t / 12.0 - 0.5)
    step_jump = np.where(t >= 14.0, 1.30, 0.0)
    x_series = season + step_jump + rng.normal(0, 0.28, len(t))
    y_series = 0.8 * season + 1.15 * step_jump + rng.normal(0, 0.28, len(t)) + 2.4
    ker = np.ones(14) / 14.0
    xb = np.convolve(np.pad(x_series, 7, mode="edge"), ker, mode="same")[7:7 + len(t)]
    yb = np.convolve(np.pad(y_series, 7, mode="edge"), ker, mode="same")[7:7 + len(t)]
    ax_a.plot(t, y_series, color=ORANGE, alpha=0.38, lw=0.85)
    ax_a.plot(t, yb, color=ORANGE, lw=1.7)
    ax_a.plot(t, x_series, color=BLUE, alpha=0.38, lw=0.85)
    ax_a.plot(t, xb, color=BLUE, lw=1.7)
    ax_a.axvline(14.0, color=INK, lw=0.9, ls=":")
    ax_a.text(14.5, -1.15, "Watch\nupgrade", fontsize=6.4, color=INK2, va="bottom", ha="left")
    ax_a.text(0.04, 0.95, "Raw r = +0.68 (spurious)\n30-day z ρ = +0.02 (null)",
              transform=ax_a.transAxes, va="top", fontsize=6.5, color=INK,
              bbox=dict(boxstyle="round,pad=0.22", facecolor="#f7f7f4", edgecolor="none"))
    ax_a.set_xlim(0, 24); ax_a.set_ylim(-1.35, 5.2)
    ax_a.set_xticks([0, 12, 24], ["0", "1 yr", "2 yr"], fontsize=7.2); ax_a.set_yticks([])
    ax_a.set_ylabel("Two unrelated metrics (simulated)", fontsize=6.8, labelpad=2)
    ax_a.set_xlabel("Tracking timeline", fontsize=7.5)
    ax_a.set_title("A  Drift & hardware jumps", loc="left", fontsize=8.5, fontweight="bold", color=INK, pad=6)

    # Panel B: Opportunistic timing
    ax_b = fig.add_subplot(gs[0, 1])
    tm = np.linspace(-60, 3, 220)
    hr_elev = np.where(tm < -54, 2.0, np.where(tm < -7, 21.5 - 17.5 * np.exp(-(tm + 54) / 8.0), 3.0))
    mask_rec = tm >= -7
    hr_elev[mask_rec] = 3.0 + 18.5 * np.exp(-(tm[mask_rec] + 7.0) / 5.5)
    ax_b.axvspan(-54, -7, color="#fde9df", alpha=0.85, lw=0)
    ax_b.axvspan(-7, 0, color="#e3effc", alpha=0.95, lw=0)
    ax_b.plot(tm, hr_elev, color=ORANGE, lw=1.9)
    ax_b.axvline(0, color=BLUE, lw=1.3, ls="--")
    ax_b.scatter([0], [hr_elev[np.argmin(np.abs(tm - 0))]], s=28, color=BLUE, zorder=5)
    ax_b.text(-31, 26.2, "Urban walk\n(≥1,000 steps, ~73 dBA)", ha="center", va="top", fontsize=6.3, color="#b54418", fontweight="bold")
    ax_b.text(-3.5, 21.8, "Still", ha="center", va="top", fontsize=6.1, color="#1c5ca6", fontweight="bold")
    ax_b.annotate("60-s SDNN\nsampled\n(HR +6.6 bpm)", xy=(0, 8.2), xytext=(-47, 7.6),
                  fontsize=6.2, color=INK,
                  bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=BLUE, lw=0.7),
                  arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.8, shrinkB=3))
    ax_b.set_xlim(-60, 4); ax_b.set_ylim(0, 28.0)
    ax_b.set_xticks([-60, -30, -7, 0], ["−60", "−30", "−7", "0"], fontsize=7.2); ax_b.set_yticks([])
    ax_b.set_ylabel("Heart rate above rest (schematic)", fontsize=6.8, labelpad=2)
    ax_b.set_xlabel("Minutes before HRV reading", fontsize=7.5)
    ax_b.set_title("B  Opportunistic timing", loc="left", fontsize=8.5, fontweight="bold", color=INK, pad=6)

    # Panel C: Multiplicity & heuristics
    ax_c = fig.add_subplot(gs[0, 2])
    rules_sim = S["B_screen_mixed"]["rules"]
    fp_rates = [
        100.0 * rules_sim["naive_bh"]["fdp"]["mean"],
        100.0 * rules_sim["app_median_d20"]["fdp"]["mean"],
        100.0 * rules_sim["app_top10_raw"]["fdp"]["mean"],
        100.0 * rules_sim["full_screen"]["fdp"]["mean"],
    ]
    bars_labels = ["Raw\n+ FDR", "Median\nsplit", "Top-10\nraw", "Full\nscreen"]
    cols_c = [MUTED, GOLD, ORANGE, BLUE]
    for i, (v, col) in enumerate(zip(fp_rates, cols_c)):
        ax_c.bar(i, v, width=0.55, color=col)
        y_txt = v + 4.5 if i == 3 else v + 2.5
        ax_c.text(i, y_txt, f"{v:.1f}%" if v < 10 else f"{v:.0f}%",
                  ha="center", va="bottom", fontsize=6.8,
                  color=BLUE if i == 3 else INK2, fontweight="bold" if i == 3 else "normal")
    ax_c.axhline(5.0, color=INK, lw=0.8, ls="--")
    ax_c.annotate("5% target", xy=(2.52, 5.0), xytext=(2.95, 28.0),
                  ha="center", va="bottom", fontsize=5.8, color=INK,
                  bbox=dict(boxstyle="round,pad=0.14", facecolor="white", alpha=0.9, edgecolor="none"),
                  arrowprops=dict(arrowstyle="->", color=INK, lw=0.65, shrinkA=1, shrinkB=1))
    ax_c.set_xticks(np.arange(4), bars_labels, fontsize=6.8)
    ax_c.set_ylim(0, 114); ax_c.set_ylabel("Realized FDR (%)", fontsize=7.4, labelpad=2)
    ax_c.grid(axis="y", color=GRID, lw=0.6); ax_c.set_axisbelow(True)
    ax_c.set_title("C  Multiplicity & heuristics", loc="left", fontsize=8.5, fontweight="bold", color=INK, pad=6)

    # Panel D: Definitional & contextual
    ax_d = fig.add_subplot(gs[0, 3])
    ax_d.axis("off"); ax_d.set_xlim(0, 10); ax_d.set_ylim(0, 10)
    ax_d.set_title("D  Definitional & contextual pairs", loc="left", fontsize=8.5, fontweight="bold", color=INK, pad=6)
    ax_d.add_patch(FancyBboxPatch((0.15, 5.25), 9.7, 4.10, boxstyle="round,pad=0.10,rounding_size=0.32",
                                  facecolor="#fdf3ec", edgecolor=ORANGE, lw=0.85))
    ax_d.text(0.55, 8.60, "Definitional coupling (algorithmic)", fontsize=6.6, fontweight="bold", color="#b54418")
    ax_d.text(0.55, 7.05, "Walking speed ↔ Exercise min", fontsize=6.5, color=INK)
    ax_d.text(0.55, 5.75, "Fitbit Stress Score ↔ Sleep/HRV", fontsize=6.1, color=INK2)
    ax_d.add_patch(FancyBboxPatch((0.15, 0.50), 9.7, 4.10, boxstyle="round,pad=0.10,rounding_size=0.32",
                                  facecolor="#ebf8f2", edgecolor=AQUA, lw=0.85))
    ax_d.text(0.55, 3.85, "Contextual co-occurrence", fontsize=6.6, fontweight="bold", color="#117a53")
    ax_d.text(0.55, 2.30, "Watch steps ↔ Ambient noise", fontsize=6.5, color=INK)
    ax_d.text(0.55, 1.00, "Shared outdoor commute (ρ = +0.30)", fontsize=6.1, color=INK2)

    # Panel E: Six-step pipeline + updated 3 pillars (highlighting N=87 dual external cohort!)
    ax_e = fig.add_subplot(gs[1, :])
    ax_e.axis("off"); ax_e.set_xlim(-0.02, 12.10); ax_e.set_ylim(-0.06, 4.42)
    lat = S.get("H_latency_benchmark", {}).get("benchmarks", {})
    ms_1y = lat.get("full_screen_1yr_19metrics", {}).get("median_ms", 126)
    ms_7y = lat.get("full_screen_7_5yr_19metrics", {}).get("median_ms", 362)
    s = R["scan"]
    ax_e.text(0.0, 4.16,
              f"E  Six-step wearscreen pipeline (18 eligible of 19 metrics → {s['n_tests']} tests; O(n log n) FFT, {ms_1y:.0f}–{ms_7y:.0f} ms)",
              fontsize=8.6, fontweight="bold", color=INK)

    stages = [
        ("1  Rolling baseline", "Within-person z vs\nown prior 30 days\n(+ monthly MAD check)", "Absorbs drift & jumps", "#eef4fc", BLUE),
        ("2  Rank partial ρ", "Residualize on\nweekday schedule &\nWatch step z-score", "+ lag-1 Yd for next-day", "#eef4fc", BLUE),
        ("3  Shift / surrogate", "FFT circular-shift\n(min 30 d) or Fourier\nphase surrogates", "Preserves serial AR", "#eef4fc", BLUE),
        ("4  FDR control", "Benjamini–Hochberg\nstep-up FDR across\nall tested pairs", f"{s['n_tests']} → {s['n_fdr']} (q = 0.05)", "#eef4fc", BLUE),
        ("5  Size & stability", "Require |ρ| ≥ 0.10,\nsame sign & |ρ| ≥ 0.05\nin both record halves", f"{s['n_fdr']} → {s['n_stable']} stable", "#eef4fc", BLUE),
        ("6  Mechanism audit", "Filter same-domain,\ndefinitional & context;\n60-min walking audit", "4 unexplained", "#e8f7f0", AQUA),
    ]
    w_box, gap = 1.79, 0.23
    for idx_s, (head, body_txt, foot_txt, bg, edge) in enumerate(stages):
        x0 = 0.05 + idx_s * (w_box + gap)
        ax_e.add_patch(FancyBboxPatch((x0, 1.66), w_box, 2.15,
                                      boxstyle="round,pad=0.04,rounding_size=0.14",
                                      facecolor=bg, edgecolor=edge, linewidth=0.95))
        ax_e.text(x0 + 0.10, 3.60, head, fontsize=6.9, fontweight="bold", color=INK, va="top")
        ax_e.text(x0 + 0.10, 2.78, body_txt, fontsize=6.2, color=INK2, va="center", linespacing=1.24)
        ax_e.text(x0 + w_box / 2, 1.82, foot_txt, fontsize=6.25, fontweight="bold",
                  color="#117a53" if idx_s == 5 else BLUE, ha="center", va="bottom")
        if idx_s < len(stages) - 1:
            ax_e.annotate("", xy=(x0 + w_box + gap - 0.03, 2.74), xytext=(x0 + w_box + 0.03, 2.74),
                          arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.0))

    pillars_wrapped = [
        ("Simulations · ADEMP, LMM & MNAR benchmarks",
         "Benchmarked vs LMM, AR(1), GLS, first-diff, HAC\n& heuristics: 4.5–6.2% core Type I error, 2.5% FDR;\nMNAR & skewed-confounder limits mapped."),
        ("Public Fitbit cohorts (N=87; 71 contrib.)",
         "PMData (N=16 Versa 2) + LifeSnaps (N=71 Sense, 55\ncontrib. w/ HRV): retains 22–25% of raw FDR hits;\n6/8 physiological + 1 definitional controls passed."),
        ("Apple Watch development record (7.5 yr)",
         "2,726 d · 3 Apple Watches · 7,810 SDNN readings:\n169 raw FDR hits → 4 unexplained; 8× AFib density\njump; prior-hour walking explains 59% of HRV gap."),
    ]
    pw, pgap = 3.84, 0.18
    for ip, (ptitle, pdesc) in enumerate(pillars_wrapped):
        px = 0.05 + ip * (pw + pgap)
        ax_e.add_patch(FancyBboxPatch((px, 0.04), pw, 1.36,
                                      boxstyle="round,pad=0.04,rounding_size=0.12",
                                      facecolor="#fafaf8", edgecolor="#d2d1cc", linewidth=0.8))
        ax_e.text(px + 0.12, 1.26, ptitle, fontsize=6.75, fontweight="bold", color=INK, va="top")
        ax_e.text(px + 0.12, 0.58, pdesc, fontsize=6.05, color=INK2, va="center", linespacing=1.24)

    save_both(fig, "fig1_overview_jmir")


# ==============================================================================
# 2. Figure 5: ADEMP Simulation Benchmark (American English + JMIR P-style)
# ==============================================================================
def make_fig5():
    fig, ax = plt.subplots(2, 2, figsize=(7.7, 5.85))
    for a in ax.flat:
        a.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True)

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
    w = 0.118; x = np.arange(len(scen))
    for k, (key, lab, c) in enumerate(meth):
        ax[0, 0].bar(x + (k - 3) * w, [A[s]['fpr'][key] for s in scen], w * 0.94, color=c, label=lab)
    ax[0, 0].axhline(0.05, color=INK, lw=0.9, ls='--')
    ax[0, 0].set_xticks(x, labels)
    ax[0, 0].set_ylabel('False-positive rate (α = .05)')
    ax[0, 0].set_ylim(0, 1.12); ax[0, 0].set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax[0, 0].legend(fontsize=5.6, loc='upper left', ncol=2, columnspacing=0.8, handlelength=1.4,
                    frameon=True, facecolor='white', edgecolor='none', framealpha=0.95)
    ax[0, 0].set_title('A  Single test, no true association', loc='left', fontsize=9, fontweight='bold', color=INK)

    Bmix = S['B_screen_mixed']; M = Bmix['rules']
    n_true, n_null = int(Bmix['n_planted']), int(Bmix['n_strict_null'])
    rules_b = [('naive_bh', 'Raw\n+ FDR'), ('app_median_d20', 'Median\nsplit'),
               ('app_top10_raw', 'Top-10\nraw'), ('shift_bh', 'Shift\n+ FDR'), ('full_screen', 'Full\nscreen')]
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
        fp_r = round(fp + 1e-9, 2)
        lbl_fp = f"{fp_r:.2f}" if fp < 1 else (f"{fp:.1f}" if fp < 10 else f"{fp:.0f}")
        ax[0, 1].text(i + 0.17, fp + (0.45 if fp < 10 else fp * 0.16), lbl_fp, ha='center', va='bottom', fontsize=6.2, color=INK2)
    ax[0, 1].text(0.98, 0.72,
                  f"Realized FDR:\nTop-10 raw: {100*M['app_top10_raw']['fdp']['mean']:.0f}%\nShift + FDR: {100*M['shift_bh']['fdp']['mean']:.1f}%\nFull screen: {100*M['full_screen']['fdp']['mean']:.1f}%",
                  transform=ax[0, 1].transAxes, ha='right', va='top', fontsize=6.1, color=INK2,
                  bbox=dict(boxstyle='round,pad=0.23', facecolor='#f7f7f5', edgecolor='none'))
    ax[0, 1].set_xticks(xb, [l for _, l in rules_b], fontsize=7.0)
    ax[0, 1].set_ylabel('Associations declared per record')
    ax[0, 1].legend(fontsize=6.3, loc='upper right', frameon=True, facecolor='white', edgecolor='none', framealpha=0.92)
    ax[0, 1].set_title(f'B  19-metric screen ({n_true} true + {n_null} null)', loc='left', fontsize=9, fontweight='bold', color=INK)

    C = S['C_power_length_typical_wear']['results']; Ccmp = S['C_power_comparison_rho20']['results']
    Ls = list(C); xd = [C[L]['eligible_days_median'] for L in Ls]
    for rho, c in [('0.10', MUTED), ('0.15', GOLD), ('0.20', BLUE), ('0.30', AQUA)]:
        ax[1, 0].plot(xd, [C[L]['by_rho'][rho]['power_single'] for L in Ls], marker='o', ms=3, lw=1.8, color=c, label=f"30-day z, ρ = {rho}")
    ax[1, 0].plot(xd, [Ccmp[L]['power_first_diff_shift'] for L in Ls], marker='s', ms=2.8, color=ORANGE, lw=1.4, ls='-.', label='First-diff, ρ = 0.20')
    ax[1, 0].plot(xd, [C[L]['by_rho']['0.20']['power_screen'] for L in Ls], marker='o', ms=2.5, color=BLUE, lw=1.2, ls='--', label='Full screen, ρ = 0.20')
    ax[1, 0].axhline(0.8, xmin=0.45, color=MUTED, lw=0.8, ls='--'); ax[1, 0].axvline(180, color=MUTED, lw=0.8)
    ax[1, 0].set_xscale('log'); ax[1, 0].set_xticks([40, 60, 120, 180, 360, 600], ['40', '60', '120', '180', '360', '600'])
    ax[1, 0].set_xlabel('Analyzable days per participant (typical wear)')
    ax[1, 0].set_ylabel('Power (one participant, P<.05)')
    ax[1, 0].set_ylim(0, 1.40); ax[1, 0].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax[1, 0].legend(fontsize=5.8, loc='upper left', ncol=2, frameon=True, facecolor='white', edgecolor='none', framealpha=0.95)
    ax[1, 0].set_title('C  Single-person power by record length', loc='left', fontsize=9, fontweight='bold', color=INK)

    D = S['D_power_pooled']['results']; ks = [3, 5, 8, 10, 15, 20, 30]
    for mu, tau, c, ls in [(0.10, 0.00, ORANGE, '-'), (0.10, 0.10, ORANGE, '--'), (0.15, 0.00, BLUE, '-'), (0.15, 0.10, BLUE, '--')]:
        ax[1, 1].plot(ks, [D[f'L365_mu{mu:.2f}_tau{tau:.2f}_k{k}']['p025'] for k in ks], marker='o', ms=3, lw=1.8, color=c, ls=ls,
                      label=f"ρ = {mu:.2f}, τ = {tau:.2f}")
    ax[1, 1].plot(ks, [D[f'L365_mu0.00_tau0.00_k{k}']['p025'] for k in ks], color=INK, lw=0.9, ls=':', label='ρ = 0, τ = 0.00 (false +)')
    ax[1, 1].plot(ks, [D[f'L365_mu0.00_tau0.10_k{k}']['p025'] for k in ks], color=INK, lw=0.9, ls='-.', label='ρ = 0, τ = 0.10 (false +)')
    ax[1, 1].axhline(0.025, color=MUTED, lw=0.6); ax[1, 1].axhline(0.8, color=MUTED, lw=0.8, ls='--')
    ax[1, 1].set_xlabel('Participants (each ≈ 1 year of typical wear)')
    ax[1, 1].set_ylabel('Power (pooled, one-sided P<.025)')
    ax[1, 1].set_ylim(0, 1.03)
    ax[1, 1].legend(fontsize=6.3, loc='lower right', frameon=True, facecolor='white', edgecolor='none', framealpha=0.95)
    ax[1, 1].set_title('D  Multi-participant pooled power', loc='left', fontsize=9, fontweight='bold', color=INK)

    fig.tight_layout()
    save_both(fig, "fig5_simulation_jmir")


# ==============================================================================
# 3. Figure 6: Dual-Cohort Cross-Device Validation (PMData N=16 + LifeSnaps N=71)
# ==============================================================================
def make_fig6(with_weekend: bool = True, stem: str = "fig6_dual_cohort_jmir"):
    if with_weekend:
        fig = plt.figure(figsize=(11.6, 5.05))
        ax_a = fig.add_axes([0.052, 0.14, 0.195, 0.74])
        ax_b = fig.add_axes([0.425, 0.14, 0.270, 0.74])
        ax_c = fig.add_axes([0.795, 0.14, 0.190, 0.74])
    else:
        fig = plt.figure(figsize=(8.9, 5.05))
        ax_a = fig.add_axes([0.068, 0.14, 0.265, 0.74])
        ax_b = fig.add_axes([0.575, 0.14, 0.385, 0.74])

    # Panel A: Dual screening funnel (PMData vs LifeSnaps)
    stages = ['Raw\nP<.05', 'Raw\n+ FDR', 'Shift\n+ FDR', 'Stable\nscreen']
    pm_vals = [PM['naive']['pooled_raw_p05'], PM['naive']['pooled_raw_bh'], PM['screen']['n_fdr'], PM['screen']['n_stable']]
    ls_vals = [LS['naive']['pooled_raw_p05'], LS['naive']['pooled_raw_bh'], LS['screen']['n_fdr'], LS['screen']['n_stable']]
    xa = np.arange(len(stages))
    w = 0.36
    ax_a.bar(xa - w/2, pm_vals, w, color=[MUTED, "#9b9a95", "#6aa0e6", BLUE], label='PMData (N=16, 570 tests)')
    ax_a.bar(xa + w/2, ls_vals, w, color=["#bdbcb7", "#c9c8c3", "#6cd3ae", AQUA], label='LifeSnaps (N=71, 625 tests)')
    for i in range(len(stages)):
        ax_a.text(xa[i] - w/2, pm_vals[i] + 8, str(pm_vals[i]), ha='center', va='bottom', fontsize=6.6,
                  color=BLUE if i == 3 else INK2, fontweight='bold' if i == 3 else 'normal')
        ax_a.text(xa[i] + w/2, ls_vals[i] + 8, str(ls_vals[i]), ha='center', va='bottom', fontsize=6.6,
                  color="#117a53" if i == 3 else INK2, fontweight='bold' if i == 3 else 'normal')
    ax_a.annotate("−78% vs\nraw FDR", xy=(3 - w/2, pm_vals[3] + 24), xytext=(1.98, 258),
                  ha='center', fontsize=6.4, fontweight='bold', color=BLUE,
                  arrowprops=dict(arrowstyle='->', color=BLUE, lw=0.8))
    ax_a.annotate("−75% vs\nraw FDR", xy=(3 + w/2, ls_vals[3] + 24), xytext=(3.05, 212),
                  ha='center', fontsize=6.4, fontweight='bold', color="#117a53",
                  arrowprops=dict(arrowstyle='->', color="#117a53", lw=0.8))
    ax_a.set_xticks(xa, stages, fontsize=7.0)
    ax_a.set_ylim(0, 445)
    ax_a.set_ylabel('Pair–lag tests surviving', fontsize=7.8)
    ax_a.grid(axis='y', color=GRID, lw=0.6); ax_a.set_axisbelow(True)
    from matplotlib.patches import Patch
    ax_a.legend(handles=[Patch(color=BLUE, label='PMData (N=16, Versa 2)'),
                         Patch(color=AQUA, label='LifeSnaps (N=71; 55 contrib.)')],
                loc='upper right', fontsize=5.8, frameon=True, facecolor='white', edgecolor='none', framealpha=0.92)
    ax_a.set_title('A  Screening funnel (2 cohorts)', loc='left', fontsize=8.8, fontweight='bold', color=INK, pad=8)

    # Panel B: Positive controls & replicated cross-cohort couplings
    pm_tests = pickle.load(open(f"{OUT}/pmdata_figdata.pkl", "rb"))["tests"]
    ls_tests = pickle.load(open(f"{OUT}/lifesnaps_figdata.pkl", "rb"))["tests"]

    def find_t(tlist, x, y, lag):
        for t in tlist:
            if t['x'] == x and t['y'] == y and t['lag'] == lag:
                return t
            if lag == 0 and t['x'] == y and t['y'] == x and t['lag'] == 0:
                return t
        raise KeyError((x, y, lag))

    selected = [
        # (cohort, label, x, y, lag, color)
        ('PM', 'Device ↔ self sleep* [PM]',           'sleep_dur', 'sleep_h_self', 0, BLUE),
        ('PM', 'Alcohol → next-day RHR* [PM]',       'alcohol',   'rhr',          1, BLUE),
        ('PM', 'Active min → next-day RHR [PM]',     'exercise',  'rhr',          1, BLUE),
        ('PM', 'Load → next-day soreness* [PM]',     'load',      'soreness',     1, BLUE),
        ('LS', 'Exercise → next-day RHR [LS]',       'exercise',  'rhr',          1, AQUA),
        ('LS', 'Stress score ↔ sleep* [LS, def.]',   'stress_score', 'sleep_dur', 0, GOLD),
        ('LS', 'Sleep duration ↔ tired* [LS]',       'sleep_dur', 'tired',        0, AQUA),
        ('LS', 'Exercise → next-day HRV [LS]',       'exercise',  'rmssd',        1, AQUA),
        ('LS', 'HR zone → next-day HRV [LS]',        'zone',      'rmssd',        1, AQUA),
        ('LS', 'HRV ↔ breathing rate [LS]',          'rmssd',     'resp_rate',    0, AQUA),
        ('LS', 'HRV ↔ resting HR* [LS]',             'rmssd',     'rhr',          0, AQUA),
        ('LS', 'HRV ↔ NREM sleep HR* [LS]',          'rmssd',     'nremhr',       0, AQUA),
    ]
    yb = np.arange(len(selected))[::-1]
    ax_b.axvline(0, color=MUTED, lw=0.8)
    ax_b.axvspan(-0.10, 0.10, color='#f3f2ee', zorder=0)
    for row_i, (coh, lbl, xk, yk, lag, col) in enumerate(selected):
        t = find_t(pm_tests if coh == 'PM' else ls_tests, xk, yk, lag)
        y0 = yb[row_i]
        # Individual participant dots (subtle grey)
        per_p = t['per_participant']
        ax_b.scatter(per_p, np.full(len(per_p), y0) + np.linspace(-0.16, 0.16, len(per_p)),
                     s=6.5, color='#b8b7b2', alpha=0.55, zorder=2, lw=0)
        # Split-half diamonds
        ax_b.scatter([t['rho_half1'], t['rho_half2']], [y0, y0], s=20, facecolors='white',
                     edgecolors=ORANGE, marker='D', lw=0.95, zorder=4)
        # Pooled rho
        ax_b.scatter([t['rho']], [y0], s=32, color=col, zorder=5)
        ax_b.text(0.86, y0, f"k={t['k']}", va='center', ha='left', fontsize=6.2, color=INK2)

    # Subtle separator between PMData and LifeSnaps rows
    ax_b.axhline(7.5, color='#d5d4cf', lw=0.7, ls='--')
    ax_b.set_yticks(yb, [s[1] for s in selected], fontsize=6.6)
    ax_b.set_xlim(-0.98, 1.04)
    ax_b.set_xlabel('Within-person partial ρ', fontsize=7.8)
    ax_b.grid(axis='x', color=GRID, lw=0.6); ax_b.set_axisbelow(True)
    # Minimal legend
    h_p = ax_b.scatter([], [], s=24, color=BLUE, label='PMData pooled')
    h_l = ax_b.scatter([], [], s=24, color=AQUA, label='LifeSnaps pooled')
    h_h = ax_b.scatter([], [], s=18, facecolors='white', edgecolors=ORANGE, marker='D', lw=0.9, label='1st / 2nd half')
    ax_b.legend(handles=[h_p, h_l, h_h], loc='lower right', fontsize=5.8, frameon=True, facecolor='white', edgecolor='none', framealpha=0.9)
    ax_b.set_title('B  Positive controls & replicated links', loc='left', fontsize=8.8, fontweight='bold', color=INK, pad=8)

    if with_weekend:
        _weekend_panel(ax_c, 'C  Weekend dissociation')

    save_both(fig, stem)


def make_figS6_weekend():
    fig = plt.figure(figsize=(4.8, 4.2))
    ax = fig.add_axes([0.30, 0.13, 0.64, 0.76])
    _weekend_panel(ax, 'Weekend − weekday differences (exploratory)')
    save_both(fig, "figS6_weekend_jmir")


def _weekend_panel(ax_c, title):
    # Panel C: Replicated Weekend Autonomic Paradox (PMData + LifeSnaps)
    wk_items = [
        # (label, diff_z, p, k, color)
        ('NREM HR [LS]',       LS['weekend']['nremhr']['mean_diff_z'],       LS['weekend']['nremhr']['p_wilcoxon'],       LS['weekend']['nremhr']['k'],       ORANGE),
        ('Resting HR [PM]',    PM['weekend']['rhr']['mean_diff_z'],          PM['weekend']['rhr']['p_wilcoxon'],          PM['weekend']['rhr']['k'],          ORANGE),
        ('Resting HR [LS]',    LS['weekend']['rhr']['mean_diff_z'],          LS['weekend']['rhr']['p_wilcoxon'],          LS['weekend']['rhr']['k'],          ORANGE),
        ('Nocturnal HRV [LS]', LS['weekend']['rmssd']['mean_diff_z'],        LS['weekend']['rmssd']['p_wilcoxon'],        LS['weekend']['rmssd']['k'],        ORANGE),
        ('Stress score [LS]',  LS['weekend']['stress_score']['mean_diff_z'], LS['weekend']['stress_score']['p_wilcoxon'], LS['weekend']['stress_score']['k'], ORANGE),
        ('Relaxed EMA [PM]',   PM['weekend']['stress']['mean_diff_z'],       PM['weekend']['stress']['p_wilcoxon'],       PM['weekend']['stress']['k'],       BLUE),
        ('Rested EMA [LS]',    LS['weekend']['rested']['mean_diff_z'],       LS['weekend']['rested']['p_wilcoxon'],       LS['weekend']['rested']['k'],       BLUE),
        ('Tired EMA [LS]',     LS['weekend']['tired']['mean_diff_z'],        LS['weekend']['tired']['p_wilcoxon'],        LS['weekend']['tired']['k'],        BLUE),
    ]
    yc = np.arange(len(wk_items))[::-1]
    ax_c.axvline(0, color=INK, lw=0.8)
    ax_c.axhline(2.5, color='#d5d4cf', lw=0.75, ls='--')
    for i, (lbl, val, pv, kv, col) in enumerate(wk_items):
        ax_c.barh(yc[i], val, height=0.58, color=col, alpha=0.88)
        sig = '**' if pv < 0.01 else ('*' if pv < 0.05 else '')
        if val >= 0:
            ax_c.text(val + 0.018, yc[i], f"{val:+.2f}{sig}", va='center', ha='left', fontsize=6.4, color=INK)
        else:
            ax_c.text(val - 0.018, yc[i], f"{val:+.2f}{sig}", va='center', ha='right', fontsize=6.4, color=INK)
    ax_c.text(-0.44, 7.22, "Physiological\n(higher load)", fontsize=5.9, color="#b54418", ha='left', va='top', fontweight='bold')
    ax_c.text(-0.44, 2.22, "Self-report\n(more relaxed)", fontsize=5.9, color=BLUE, ha='left', va='top', fontweight='bold')
    ax_c.set_yticks(yc, [w[0] for w in wk_items], fontsize=6.6)
    ax_c.set_xlim(-0.47, 0.54)
    ax_c.set_xlabel('Weekend − weekday (within-person z)', fontsize=7.5)
    ax_c.grid(axis='x', color=GRID, lw=0.6); ax_c.set_axisbelow(True)
    ax_c.set_title(title, loc='left', fontsize=8.8, fontweight='bold', color=INK, pad=8)




# ==============================================================================
# 4. Multimedia Appendix Figure S4: LMM, MNAR, and Window Sensitivity Extensions
# ==============================================================================
def make_figS4():
    fig, ax = plt.subplots(1, 3, figsize=(10.2, 3.35))
    for a in ax:
        a.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True)

    # Panel A: Multi-participant LMM vs wearscreen (k=20, 365d)
    e1b = SE['ext1b_lmm_multi_participant']
    e1b_g = SE['ext1b_S3_null_effect_gate']
    meths = [
        ('Raw LMM\n(RI)',      e1b['S2_null']['lmm_raw_ri'],     e1b['S3_null']['lmm_raw_ri']),
        ('Raw LMM\n+ AR(1)',   e1b['S2_null']['lmm_raw_ar1_ri'], e1b['S3_null']['lmm_raw_ar1_ri']),
        ('30-d z\nLMM (RI)',   e1b['S2_null']['lmm_30dz_ri'],    e1b['S3_null']['lmm_30dz_ri']),
        ('wearscreen\nP<.05',  e1b['S2_null']['wearscreen_pool'],e1b['S3_null']['wearscreen_pool']),
        ('wearscreen\n|ρ|≥.10',0.0,                              e1b_g['unranked_z0_gated_010']),
    ]
    xa = np.arange(len(meths)); w = 0.35
    v_s2 = [m[1] for m in meths]; v_s3 = [m[2] for m in meths]
    ax[0].bar(xa - w/2, v_s2, w, color=BLUE, label='Drift + device jumps (S2)')
    ax[0].bar(xa + w/2, v_s3, w, color=ORANGE, label='+ steps confounder (S3)')
    for i in range(len(meths)):
        ax[0].text(xa[i] - w/2, v_s2[i] + 0.015, f"{v_s2[i]:.2f}", ha='center', va='bottom', fontsize=5.8, color=BLUE)
        ax[0].text(xa[i] + w/2, v_s3[i] + 0.015, f"{v_s3[i]:.2f}", ha='center', va='bottom', fontsize=5.8, color="#b54418")
    ax[0].axhline(0.05, color=INK, lw=0.8, ls='--')
    ax[0].set_xticks(xa, [m[0] for m in meths], fontsize=6.4)
    ax[0].set_ylim(0, 0.80); ax[0].set_ylabel('Cohort false-positive rate (k = 20)')
    ax[0].legend(fontsize=6.0, loc='upper right', frameon=True, facecolor='white', edgecolor='none')
    ax[0].set_title('A  Multi-participant LMM vs wearscreen', loc='left', fontsize=8.4, fontweight='bold', color=INK)

    # Panel B: MNAR informative missingness
    e2 = SE['ext2_mnar_missingness']
    mnar_keys = [('none', 'MCAR\n(baseline)'), ('outcome_tail', 'Sick/stress\nnon-wear\n(MNAR-Y)'),
                 ('exposure_tail', 'Exposure\nnon-wear\n(MNAR-X)'), ('joint_collider', 'Joint\ncollider\n(MNAR-XY)')]
    xb = np.arange(len(mnar_keys))
    fprs = [e2[k]['null']['rate'] for k, _ in mnar_keys]
    pwrs = [e2[k]['signal_rho020']['rate'] for k, _ in mnar_keys]
    ax[1].bar(xb - w/2, fprs, w, color=ORANGE, label='Null FPR (ρ = 0)')
    ax[1].bar(xb + w/2, pwrs, w, color=BLUE, label='Power (true ρ ≈ 0.25)')
    for i in range(len(mnar_keys)):
        ax[1].text(xb[i] - w/2, fprs[i] + 0.02, f"{fprs[i]:.3f}", ha='center', va='bottom', fontsize=6.0, color="#b54418")
        ax[1].text(xb[i] + w/2, pwrs[i] + 0.02, f"{pwrs[i]:.2f}", ha='center', va='bottom', fontsize=6.0, color=BLUE)
    ax[1].axhline(0.05, color=INK, lw=0.8, ls='--')
    ax[1].set_xticks(xb, [l for _, l in mnar_keys], fontsize=6.4)
    ax[1].set_ylim(0, 1.18); ax[1].set_ylabel('Rejection rate (P<.05)')
    ax[1].legend(fontsize=6.1, loc='upper right', frameon=True, facecolor='white', edgecolor='none')
    ax[1].set_title('B  Informative missingness (MNAR)', loc='left', fontsize=8.4, fontweight='bold', color=INK)

    # Panel C: Rolling-window sensitivity (W = 7, 14, 30, 60, 90)
    e3a = SE['ext3a_window_sensitivity']
    Ws = [7, 14, 30, 60, 90]
    f_s2 = [e3a[f'W{W}']['fpr_S2_drift'] for W in Ws]
    f_s3 = [e3a[f'W{W}']['fpr_S3_conf'] for W in Ws]
    pw = [e3a[f'W{W}']['power_rho020'] for W in Ws]
    md = [e3a[f'W{W}']['median_days'] for W in Ws]
    xc = np.arange(len(Ws))
    ax[2].plot(xc, f_s2, marker='o', color=BLUE, lw=1.8, label='Null FPR (S2 drift)')
    ax[2].plot(xc, f_s3, marker='s', color=ORANGE, lw=1.6, ls='--', label='Null FPR (S3 + steps)')
    ax[2].plot(xc, pw, marker='^', color=AQUA, lw=1.8, label='Power (true signal)')
    ax[2].axvline(2, color=MUTED, lw=0.9, ls=':')
    ax[2].axhline(0.05, color=INK, lw=0.75, ls='--')
    ax[2].text(1.86, 0.50, "Default\nW = 30 d\n(380 d)", fontsize=6.2, color=INK, fontweight='bold', ha='right', va='center')
    ax[2].set_xticks(xc, [f"{W} d\n({d}d)" for W, d in zip(Ws, md)], fontsize=6.4)
    ax[2].set_xlabel('Rolling window W (median usable days)')
    ax[2].set_ylim(0, 1.12); ax[2].set_ylabel('Rate (FPR / Power)')
    ax[2].legend(fontsize=5.9, loc='center right', bbox_to_anchor=(0.99, 0.50), frameon=True, facecolor='white', edgecolor='none', framealpha=0.94)
    ax[2].set_title('C  Rolling-window sensitivity sweep', loc='left', fontsize=8.4, fontweight='bold', color=INK)

    fig.tight_layout()
    save_both(fig, "figS4_sim_extensions_jmir")


def _wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def _rounded_bars(ax, x, h, color, width=0.62, err=None):
    for xi, hi in zip(x, h):
        ax.add_patch(FancyBboxPatch((xi - width / 2, 0), width, hi, boxstyle="round,pad=0,rounding_size=0.04",
                                    mutation_aspect=1 / 60, linewidth=0, facecolor=color))
    if err is not None:
        ax.errorbar(x, h, yerr=err, fmt="none", ecolor=INK2, elinewidth=0.9, capsize=2)


def make_harmonized_discovery_figs():
    """Rebuild discovery & appendix multi-panel figures with consistent uppercase A/B/C and JMIR P-style."""
    import datetime as dt
    import math
    import matplotlib.ticker as mticker
    F = pickle.load(open(f"{OUT}/figdata.pkl", "rb"))

    # Figure 5 (reading-level context): uppercase A/B/C
    X = F["context"]; ctx = R["reading_context"]; tight = X["tight"]; quart = X["quart"]; st = X["steps"]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
    h, e = [], []
    for k in range(4):
        m = quart == k; p = tight[m].mean(); lo, hi = _wilson(tight[m].sum(), m.sum()); h.append(p); e.append([p - lo, hi - p])
    _rounded_bars(axs[0], np.arange(4), h, BLUE, err=np.array(e).T)
    cuts = ctx["noise_cuts"]
    axs[0].set_xticks(range(4)); axs[0].set_xticklabels([f"<{cuts[0]:.0f}", f"{cuts[0]:.0f}–{cuts[1]:.0f}", f"{cuts[1]:.0f}–{cuts[2]:.0f}", f"≥{cuts[2]:.0f}"])
    axs[0].set_xlabel("Noise in prior 60 min (dBA)"); axs[0].set_ylabel("Share of readings classified low")
    axs[0].set_title("A  By prior noise", loc="left", fontsize=8.8, fontweight="bold", color=INK)
    bins = [(0, 300), (300, 1000), (1000, 2000), (2000, 1e9)]; h, e = [], []
    for a, b in bins:
        m = (st >= a) & (st < b); p = tight[m].mean(); lo, hi = _wilson(tight[m].sum(), m.sum()); h.append(p); e.append([p - lo, hi - p])
    _rounded_bars(axs[1], np.arange(4), h, ORANGE, err=np.array(e).T)
    axs[1].set_xticks(range(4)); axs[1].set_xticklabels(["<300", "300–\n999", "1000–\n1999", "≥2000"])
    axs[1].set_xlabel("Steps in prior 60 min"); axs[1].set_title("B  By prior walking", loc="left", fontsize=8.8, fontweight="bold", color=INK)
    shades = ["#c6dcf5", "#8fbbec", "#5b9ae2", BLUE]; strata_c = [(0, 300, "<300"), (300, 1000, "300–999"), (1000, 1e9, "≥1000")]; wc = 0.19
    for i, (a, b, lab) in enumerate(strata_c):
        for k in range(4):
            m = (st >= a) & (st < b) & (quart == k)
            if m.sum() < 20:
                continue
            pk = tight[m].mean(); lo, hi = _wilson(tight[m].sum(), m.sum()); xk = i + (k - 1.5) * wc
            _rounded_bars(axs[2], [xk], [pk], shades[k], width=wc * 0.92, err=np.array([[pk - lo], [hi - pk]]))
    for k, lab in enumerate(["quietest quartile", "2nd", "3rd", "loudest quartile"]):
        axs[2].bar([0], [0], color=shades[k], label=lab)
    axs[2].legend(fontsize=6, loc="upper left", ncol=2, handlelength=1, columnspacing=0.8)
    axs[2].set_xticks(range(3)); axs[2].set_xticklabels([x[2] for x in strata_c]); axs[2].set_xlabel("Steps in prior 60 min")
    axs[2].set_title("C  Noise within step strata", loc="left", fontsize=8.8, fontweight="bold", color=INK)
    for ax in axs:
        ax.set_xlim(-0.6, len(ax.get_xticks()) - 0.4); ax.set_ylim(0, 0.66); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    axs[0].yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    fig.tight_layout(); save_both(fig, "fig4_reading_context_jmir")

    # Figure 6 (noise -> resting HR): uppercase A/B + JMIR P ≥ .05
    N = F["noise_rhr"]; nr = R["noise_rhr"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1.25, 1]))
    sz = N["steps_z"]; qs = np.quantile(sz, [1 / 3, 2 / 3])
    for lab, m, col in [("fewer steps than usual", sz < qs[0], BLUE), ("about usual", (sz >= qs[0]) & (sz < qs[1]), ORANGE), ("more steps than usual", sz >= qs[1], AQUA)]:
        x = N["env_z"][m]; y = N["rhr_dev"][m]; qq = np.quantile(x, np.linspace(0, 1, 6))
        cx, cy, ce = [], [], []
        for a, b in zip(qq[:-1], qq[1:]):
            mm = (x >= a) & (x <= b); cx.append(np.mean(x[mm])); cy.append(np.nanmean(y[mm])); ce.append(np.nanstd(y[mm]) / math.sqrt(mm.sum()))
        axs[0].errorbar(cx, cy, yerr=ce, color=col, marker="o", ms=4.5, lw=2, capsize=0, elinewidth=0.9, mec="white", mew=0.8)
        axs[0].plot([], [], color=col, marker="o", ms=4.5, label=lab)
    axs[0].axhline(0, color=MUTED, lw=0.8); axs[0].grid(True, color=GRID, lw=0.6); axs[0].set_axisbelow(True)
    axs[0].set_xlabel("Daytime noise, within-person z (quintile means)"); axs[0].set_ylabel("Resting HR vs prior 30 days (bpm)")
    axs[0].set_title("A  Noise and resting HR within step terciles", loc="left", fontsize=8.8, fontweight="bold", color=INK); axs[0].set_xlim(-2, 2.3)
    axs[0].legend(fontsize=7, loc="upper left", title="Steps that day", title_fontsize=7)
    ends = ["2022-06-30", "2022-12-31", "2023-06-30", "2023-12-31", "2024-06-30", "2026-06-18"]
    for j, (L, col, off) in enumerate([(90, ORANGE, -0.12), (180, BLUE, 0.12)]):
        for i, e in enumerate(ends):
            w = nr["windows_rhr"][f"{e}_{L}"]
            if "rho" not in w:
                continue
            filled = w["p"] < 0.05
            axs[1].plot(i + off, w["rho"], "o", ms=6, color=col, mfc=col if filled else "white", mew=1.6)
    axs[1].axhline(0, color=MUTED, lw=0.8); axs[1].grid(True, color=GRID, lw=0.6); axs[1].set_axisbelow(True)
    axs[1].set_xticks(range(len(ends))); axs[1].set_xticklabels([e[:7] for e in ends], rotation=35, ha="right")
    axs[1].set_ylabel("Partial ρ (noise, resting HR)"); axs[1].set_title("B  Window length", loc="left", fontsize=8.8, fontweight="bold", color=INK)
    axs[1].plot([], [], "o", color=BLUE, label="180-day window"); axs[1].plot([], [], "o", color=ORANGE, label="90-day window")
    axs[1].plot([], [], "o", color=INK2, mfc="white", label="open = P≥.05"); axs[1].legend(fontsize=7, loc="lower left")
    fig.tight_layout(); save_both(fig, "fig5_noise_rhr_jmir")

    # Appendix Figure S2 (weather null): JMIR P=.22 style
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.2), sharey=True)
    labels = [("A  Max temp ≥ 33 °C", "tmax_ge_33"), ("B  ≥ 5 °C colder than prior 30 d", "colder_5_than_prior30"), ("C  ≥ 30 °C and humidity ≥ 70%", "hot30_humid70")]
    for ax, (lab, g) in zip(axs, labels):
        w = F["weather"][g]; r = R["weather_groups"][g]
        ax.hist(w["null"], bins=30, color="#c9c8c3", rwidth=0.9)
        ax.axvspan(r["null_lo"], r["null_hi"], color="#eeede9", zorder=0)
        ax.axvline(w["obs"], color=BLUE, lw=2)
        ax.set_title(lab, loc="left", fontsize=7.8, fontweight="bold", color=INK)
        pstr = f"{r['p']:.2f}".lstrip("0")
        ax.text(0.03, 0.92, f"observed {r['hrv_pct']:+.1f}%\n(n={r['n']} d, P={pstr})", transform=ax.transAxes, va="top", fontsize=7.1, color=INK2)
        ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    axs[0].set_ylabel("Shifted-null count")
    fig.supxlabel("Mean daytime HRV on those days, relative to own 30-day baseline (%)", fontsize=8.2, color=INK2)
    fig.tight_layout(); save_both(fig, "fig3_weather_null_jmir")

    # Appendix Figure S3 (measurement conditions): uppercase A/B/C
    C = F["conditions"]; rc = R["conditions"]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3))
    pre = np.clip(C["pre5"], 0, 400); axs[0].hist(pre, bins=np.arange(0, 420, 20), color=BLUE, rwidth=0.85)
    axs[0].set_xlabel("Steps in prior 5 min"); axs[0].set_ylabel("Readings")
    axs[0].set_title("A  Activity before reading", loc="left", fontsize=8.5, fontweight="bold", color=INK)
    axs[0].text(0.97, 0.9, f"median {rc['steps_prior5min']['median']:.0f}\n{100*rc['steps_prior5min']['share_lt20']:.0f}% < 20 steps", transform=axs[0].transAxes, ha="right", va="top", color=INK2, fontsize=7.3)
    d = np.clip(C["dhr"], -20, 50); axs[1].hist(d, bins=np.arange(-20, 52, 2), color=BLUE, rwidth=0.85)
    axs[1].axvline(0, color=INK2, lw=0.8, ls="--"); axs[1].set_xlabel("HR during reading − resting HR (bpm)")
    axs[1].set_title("B  Heart rate during reading", loc="left", fontsize=8.5, fontweight="bold", color=INK)
    axs[1].text(0.97, 0.9, f"median {rc['hr_minus_resting_bpm']['median']:+.1f} bpm", transform=axs[1].transAxes, ha="right", va="top", color=INK2, fontsize=7.3)
    cnt = np.bincount(C["hours"], minlength=24); axs[2].bar(np.arange(24), cnt, color=BLUE, width=0.8)
    axs[2].set_xlabel("Hour of day"); axs[2].set_xticks([0, 6, 12, 18, 23]); axs[2].set_title("C  When readings occur", loc="left", fontsize=8.5, fontweight="bold", color=INK)
    for ax in axs:
        ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout(); save_both(fig, "fig2_conditions_jmir")

    # Appendix Figure S4 (long-horizon monthly medians): uppercase A/B
    mon = R["long_horizon"]["monthly"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4))
    def _series(k):
        ks = sorted(mon[k]); xs, ys = [], []
        for i, m in enumerate(ks):
            y, mo = int(m[:4]), int(m[5:])
            if i and (y * 12 + mo) - (int(ks[i - 1][:4]) * 12 + int(ks[i - 1][5:])) > 1:
                xs.append(dt.date(y, mo, 1)); ys.append(np.nan)
            xs.append(dt.date(y, mo, 15)); ys.append(mon[k][m])
        return xs, ys
    for k, col, lab in [("rhr", BLUE, "resting HR"), ("walkHR", ORANGE, "walking HR")]:
        x, y = _series(k); axs[0].plot(x, y, color=col, lw=1.6, marker="o", ms=2.5); axs[0].text(x[-1], y[-1], "  " + lab, color=INK2, fontsize=7, va="center")
    axs[0].set_ylabel("Monthly median (bpm)"); axs[0].set_title("A  Heart rate", loc="left", fontsize=8.8, fontweight="bold", color=INK)
    x, y = _series("hrv"); axs[1].plot(x, y, color=AQUA, lw=1.6, marker="o", ms=2.5); axs[1].set_ylabel("Monthly median daytime SDNN (ms)")
    axs[1].set_title("B  Daytime HRV", loc="left", fontsize=8.8, fontweight="bold", color=INK)
    for ax in axs:
        ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
        for d in [dt.date(2021, 10, 30), dt.date(2026, 1, 5)]:
            ax.axvline(d, color=MUTED, lw=0.7, ls=":")
        ax.axvspan(dt.date(2026, 3, 1), dt.date(2026, 6, 18), color="#eaf2fc", zorder=0)
    fig.autofmt_xdate(); fig.tight_layout(); save_both(fig, "fig7_long_horizon_jmir")


if __name__ == "__main__":
    make_fig1()
    make_fig5()
    make_fig6(with_weekend=False, stem="fig6_dual_cohort_jmir_ab")
    make_figS6_weekend()
    make_figS4()
    make_harmonized_discovery_figs()
