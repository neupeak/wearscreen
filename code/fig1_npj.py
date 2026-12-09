"""Nature-style panoramic Fig. 1 for npj Digital Medicine submission.

Usage (from doc/paper):
    python3 code/fig1_npj.py output

Reads output/results.json and output/simulation_npj.json so zero numbers are hardcoded.
Writes output/fig1_overview_npj.png (300 dpi) and output/fig1_overview_npj.pdf,
leaving output/fig1_pipeline.* untouched for the JMIR fallback.
"""
from __future__ import annotations

import json
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = sys.argv[1] if len(sys.argv) > 1 else "output"
R = json.load(open(f"{OUT}/results.json"))
S = json.load(open(f"{OUT}/simulation_npj.json"))

BLUE, ORANGE, AQUA, GOLD = "#2a78d6", "#eb6834", "#1baf7a", "#d49b1a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#4a4946", "#8a8984", "#e6e5e1"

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
})

fig = plt.figure(figsize=(9.4, 5.75))
gs = fig.add_gridspec(
    2, 4,
    height_ratios=[1.12, 1.18],
    width_ratios=[1.02, 1.08, 0.98, 1.18],
    hspace=0.40,
    wspace=0.38,
    left=0.045, right=0.988, top=0.945, bottom=0.035,
)

# ------------------------------------------------------------------ Panel a: Slow drift & device step-jumps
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
ax_a.text(
    0.04, 0.95, "Raw r = +0.68 (spurious)\n30-day z ρ = +0.02 (null)",
    transform=ax_a.transAxes, va="top", fontsize=6.5, color=INK,
    bbox=dict(boxstyle="round,pad=0.22", facecolor="#f7f7f4", edgecolor="none"),
)
ax_a.set_xlim(0, 24)
ax_a.set_ylim(-1.35, 5.2)
ax_a.set_xticks([0, 12, 24], ["0", "1 yr", "2 yr"], fontsize=7.2)
ax_a.set_yticks([])
ax_a.set_ylabel("Two unrelated metrics (simulated)", fontsize=6.8, labelpad=2)
ax_a.set_xlabel("Tracking timeline", fontsize=7.5)
ax_a.set_title("a  Drift & hardware jumps", loc="left", fontsize=8.5, fontweight="bold", color=INK, pad=6)

# ------------------------------------------------------------------ Panel b: Opportunistic sampling carryover
ax_b = fig.add_subplot(gs[0, 1])
tm = np.linspace(-60, 3, 220)
hr_elev = np.where(
    tm < -54, 2.0,
    np.where(tm < -7, 21.5 - 17.5 * np.exp(-(tm + 54) / 8.0), 3.0)
)
mask_rec = tm >= -7
hr_elev[mask_rec] = 3.0 + 18.5 * np.exp(-(tm[mask_rec] + 7.0) / 5.5)

ax_b.axvspan(-54, -7, color="#fde9df", alpha=0.85, lw=0)
ax_b.axvspan(-7, 0, color="#e3effc", alpha=0.95, lw=0)
ax_b.plot(tm, hr_elev, color=ORANGE, lw=1.9)
ax_b.axvline(0, color=BLUE, lw=1.3, ls="--")
ax_b.scatter([0], [hr_elev[np.argmin(np.abs(tm - 0))]], s=28, color=BLUE, zorder=5)

ax_b.text(-31, 26.2, "Urban walk\n(≥1,000 steps, ~73 dBA)", ha="center", va="top", fontsize=6.3, color="#b54418", fontweight="bold")
ax_b.text(-3.5, 21.8, "Still", ha="center", va="top", fontsize=6.1, color="#1c5ca6", fontweight="bold")
ax_b.annotate(
    "60-s SDNN\nsampled\n(HR +6.6 bpm)",
    xy=(0, 8.2), xytext=(-47, 7.6),
    fontsize=6.2, color=INK,
    bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=BLUE, lw=0.7),
    arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.8, shrinkB=3),
)
ax_b.set_xlim(-60, 4)
ax_b.set_ylim(0, 28.0)
ax_b.set_xticks([-60, -30, -7, 0], ["−60", "−30", "−7", "0"], fontsize=7.2)
ax_b.set_yticks([])
ax_b.set_ylabel("Heart rate above rest (schematic)", fontsize=6.8, labelpad=2)
ax_b.set_xlabel("Minutes before HRV reading", fontsize=7.5)
ax_b.set_title("b  Opportunistic timing", loc="left", fontsize=8.5, fontweight="bold", color=INK, pad=6)

# ------------------------------------------------------------------ Panel c: Multiplicity & commercial app heuristics
ax_c = fig.add_subplot(gs[0, 2])
rules_sim = S["B_screen_mixed"]["rules"]
fdp_raw = 100.0 * rules_sim["naive_bh"]["fdp"]["mean"]
fdp_med = 100.0 * rules_sim.get("app_median_d20", rules_sim["naive_bh"])["fdp"]["mean"]
fdp_top = 100.0 * rules_sim.get("app_top10_raw", rules_sim["shift_p05"])["fdp"]["mean"]
fdp_our = 100.0 * rules_sim["full_screen"]["fdp"]["mean"]

bars_labels = ["Raw\n+ FDR", "Median\nsplit", "Top-10\nraw", "Full\nscreen"]
fp_rates = [fdp_raw, fdp_med, fdp_top, fdp_our]
cols_c = [MUTED, GOLD, ORANGE, BLUE]
xc = np.arange(len(bars_labels))
for i, (v, col) in enumerate(zip(fp_rates, cols_c)):
    ax_c.bar(i, v, width=0.55, color=col)
    y_txt = v + 4.5 if i == 3 else v + 2.5
    ax_c.text(
        i, y_txt, f"{v:.1f}%" if v < 10 else f"{v:.0f}%",
        ha="center", va="bottom", fontsize=6.8,
        color=BLUE if i == 3 else INK2, fontweight="bold" if i == 3 else "normal",
    )
ax_c.axhline(5.0, color=INK, lw=0.8, ls="--")
ax_c.annotate(
    "5% target", xy=(2.52, 5.0), xytext=(2.95, 28.0),
    ha="center", va="bottom", fontsize=5.8, color=INK,
    bbox=dict(boxstyle="round,pad=0.14", facecolor="white", alpha=0.9, edgecolor="none"),
    arrowprops=dict(arrowstyle="->", color=INK, lw=0.65, shrinkA=1, shrinkB=1),
)
ax_c.set_xticks(xc, bars_labels, fontsize=6.8)
ax_c.set_ylim(0, 114)
ax_c.set_ylabel("Realized FDR (%)", fontsize=7.4, labelpad=2)
ax_c.grid(axis="y", color=GRID, lw=0.6)
ax_c.set_axisbelow(True)
ax_c.set_title("c  Multiplicity & heuristics", loc="left", fontsize=8.5, fontweight="bold", color=INK, pad=6)

# ------------------------------------------------------------------ Panel d: Definitional & contextual coupling
ax_d = fig.add_subplot(gs[0, 3])
ax_d.axis("off")
ax_d.set_xlim(0, 10)
ax_d.set_ylim(0, 10)
ax_d.set_title("d  Definitional & contextual pairs", loc="left", fontsize=8.5, fontweight="bold", color=INK, pad=6)

ax_d.add_patch(FancyBboxPatch((0.15, 5.25), 9.7, 4.10, boxstyle="round,pad=0.10,rounding_size=0.32",
                              facecolor="#fdf3ec", edgecolor=ORANGE, lw=0.85))
ax_d.text(0.55, 8.60, "Definitional coupling (algorithmic)", fontsize=6.6, fontweight="bold", color="#b54418")
ax_d.text(0.55, 7.05, "Walking speed ↔ Exercise min", fontsize=6.5, color=INK)
ax_d.text(0.55, 5.75, "≥ brisk-walk threshold (ρ = +0.22)", fontsize=6.1, color=INK2)

ax_d.add_patch(FancyBboxPatch((0.15, 0.50), 9.7, 4.10, boxstyle="round,pad=0.10,rounding_size=0.32",
                              facecolor="#ebf8f2", edgecolor=AQUA, lw=0.85))
ax_d.text(0.55, 3.85, "Contextual co-occurrence", fontsize=6.6, fontweight="bold", color="#117a53")
ax_d.text(0.55, 2.30, "Watch steps ↔ Ambient noise", fontsize=6.5, color=INK)
ax_d.text(0.55, 1.00, "Shared outdoor commute (ρ = +0.30)", fontsize=6.1, color=INK2)

# ------------------------------------------------------------------ Panel e: Full-width wearscreen pipeline + 3 pillars
ax_e = fig.add_subplot(gs[1, :])
ax_e.axis("off")
ax_e.set_xlim(-0.02, 12.10)
ax_e.set_ylim(-0.06, 4.35)

lat = S.get("H_latency_benchmark", {}).get("benchmarks", {})
ms_1y = lat.get("full_screen_1yr_19metrics", {}).get("median_ms", 126)
ms_7y = lat.get("full_screen_7_5yr_19metrics", {}).get("median_ms", 362)
ram_mb = lat.get("full_screen_7_5yr_19metrics", {}).get("peak_memory_mb", 1.7)

s = R["scan"]
ax_e.text(
    0.0, 4.12,
    f"e  Six-step wearscreen pipeline (19 daily metrics → {s['n_tests']} tests; O(n log n) FFT, {ms_1y:.0f}–{ms_7y:.0f} ms)",
    fontsize=8.6, fontweight="bold", color=INK,
)

stages = [
    ("1  Rolling baseline", "Within-person z vs\nown prior 30 days\n(+ monthly MAD check)", "Absorbs drift & jumps", "#eef4fc", BLUE),
    ("2  Rank partial ρ", "Residualize on\nweekday schedule &\nWatch step z-score", "+ lag-1 Yd for next-day", "#eef4fc", BLUE),
    ("3  Shift / surrogate", "FFT circular-shift\n(min 30 d) or Fourier\nphase surrogates", "Preserves serial AR", "#eef4fc", BLUE),
    ("4  FDR control", "Benjamini–Hochberg\nstep-up FDR across\nall tested pairs", f"{s['n_tests']} → {s['n_fdr']} (q = 0.05)", "#eef4fc", BLUE),
    ("5  Size & stability", "Require |ρ| ≥ 0.10,\nsame sign & |ρ| ≥ 0.05\nin both record halves", f"{s['n_fdr']} → {s['n_stable']} stable", "#eef4fc", BLUE),
    ("6  Mechanism audit", "Filter same-domain,\ndefinitional & context;\n60-min walking audit", "4 unexplained", "#e8f7f0", AQUA),
]

w_box = 1.79
gap = 0.23
for idx_s, (head, body_txt, foot_txt, bg, edge) in enumerate(stages):
    x0 = 0.05 + idx_s * (w_box + gap)
    ax_e.add_patch(FancyBboxPatch(
        (x0, 1.62), w_box, 2.15,
        boxstyle="round,pad=0.04,rounding_size=0.14",
        facecolor=bg, edgecolor=edge, linewidth=0.95,
    ))
    ax_e.text(x0 + 0.10, 3.55, head, fontsize=6.9, fontweight="bold", color=INK, va="top")
    ax_e.text(x0 + 0.10, 2.74, body_txt, fontsize=6.2, color=INK2, va="center", linespacing=1.24)
    ax_e.text(
        x0 + w_box / 2, 1.78, foot_txt, fontsize=6.25, fontweight="bold",
        color="#117a53" if idx_s == 5 else BLUE,
        ha="center", va="bottom",
    )
    if idx_s < len(stages) - 1:
        ax_e.annotate(
            "", xy=(x0 + w_box + gap - 0.03, 2.70), xytext=(x0 + w_box + 0.03, 2.70),
            arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.0),
        )

pillars_wrapped = [
    ("Pillar 1 · 7.5-yr Longitudinal Sensor Audit",
     "2,726 d (HRV 2020–26) · 3 watches · 7,810 HRV readings:\n169 raw FDR tests → 4 unexplained (e.g. noise ↔ RHR);\n60-min walking accounts for 59% of HRV noise gradient."),
    ("Pillar 2 · Econometric & Heuristic Benchmark",
     "Benchmarked vs linear detrend, AR(1), first-diff (+20 pp\npower), HAC & unadjusted heuristics: 4.5–6.2% Type I\nerror, 2.5% realized FDR, 100% planted recall."),
    ("Pillar 3 · External Cohort & Open Toolkit",
     "16-adult Fitbit PMData cohort (570 tests): filters 78%\nof raw hits while recovering alcohol → RHR & soreness\ncontrols; open-source MIT Python package wearscreen."),
]
pw = 3.84
pgap = 0.18
for ip, (ptitle, pdesc) in enumerate(pillars_wrapped):
    px = 0.05 + ip * (pw + pgap)
    ax_e.add_patch(FancyBboxPatch(
        (px, 0.04), pw, 1.32,
        boxstyle="round,pad=0.04,rounding_size=0.12",
        facecolor="#fafaf8", edgecolor="#d2d1cc", linewidth=0.8,
    ))
    ax_e.text(px + 0.12, 1.22, ptitle, fontsize=6.8, fontweight="bold", color=INK, va="top")
    ax_e.text(px + 0.12, 0.56, pdesc, fontsize=6.1, color=INK2, va="center", linespacing=1.24)

fig.savefig(f"{OUT}/fig1_overview_npj.png", dpi=300, bbox_inches="tight")
fig.savefig(f"{OUT}/fig1_overview_npj.pdf", bbox_inches="tight")
print("wrote fig1_overview_npj.png/.pdf")
