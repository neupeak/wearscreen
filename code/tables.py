"""Emit manuscript tables (markdown) straight from results.json. Usage: python tables.py <outdir>"""
import sys, json
OUT = sys.argv[1]; R = json.load(open(f"{OUT}/results.json"))
NAMES = dict(hrv='Daytime HRV (SDNN)', rhr='Resting HR', walkHR='Walking HR average', spo2='SpO2', walkSpeed='Walking speed',
             stepLen='Step length', doubleSupport='Double-support time', asym='Walking asymmetry', stairUp='Stair ascent speed',
             steps='Steps (Watch)', exercise='Exercise minutes', stand='Stand minutes', flights='Flights climbed',
             phones='Headphone level', env='Environmental noise (07–22 h)', tmax='Max temperature', humidity='Mean humidity',
             sunshine='Sunshine duration', daylight='Time in daylight')
def cat(x):
    a, b = x['x'], x['y']; pair = {a, b}
    if x['same_family']: return 'Same domain'
    if 'exercise' in pair and pair & {'walkSpeed', 'stepLen', 'doubleSupport', 'walkHR', 'stairUp'}: return 'Definitional'
    if pair & {'env', 'phones'} and pair & {'steps', 'stand', 'walkSpeed', 'stepLen'}: return 'Contextual co-occurrence'
    if pair in ({'env', 'rhr'}, {'env', 'walkHR'}, {'tmax', 'stairUp'}): return 'Unexplained'
    return 'Weak'
d = R['data']['days_per_series']
lines = ["| Metric | Days with data |", "|---|---|"]
for k in NAMES:
    if k in d: lines.append(f"| {NAMES[k]} | {d[k]} |")
open(f"{OUT}/table1_data.md", "w").write("\n".join(lines) + "\n")
s = R['scan']
t2 = ["| Stage | Tests remaining |", "|---|---|", f"| Pairs × lags with ≥300 overlapping days | {s['n_tests']} |",
      f"| Benjamini–Hochberg FDR 5% (circular-shift p) | {s['n_fdr']} |",
      f"| + \\|ρ\\| ≥ 0.10 and split-half agreement (same sign, both \\|ρ\\| ≥ 0.05) | {s['n_stable']} |",
      f"| of which same-domain | {s['n_stable_within']} |", f"| of which cross-domain | {s['n_stable_cross']} |"]
open(f"{OUT}/table2_funnel.md", "w").write("\n".join(t2) + "\n")
t3 = ["| Category | Pair | Lag | Partial ρ (halves) | n days |", "|---|---|---|---|---|"]
order = ['Unexplained', 'Weak', 'Definitional', 'Contextual co-occurrence']
for c in order:
    for x in sorted([x for x in s['stable'] if cat(x) == c], key=lambda x: -abs(x['rho'])):
        pair = f"{NAMES[x['x']]} → next-day {NAMES[x['y']][0].lower() + NAMES[x['y']][1:]}" if x['lag'] else f"{NAMES[x['x']]} – {NAMES[x['y']]}"
        t3.append(f"| {c} | {pair} | {'next day' if x['lag'] else 'same day'} | {x['rho']:+.2f} ({x['r1']:+.2f} / {x['r2']:+.2f}) | {x['n']} |")
open(f"{OUT}/table3_cross.md", "w").write("\n".join(t3) + "\n")
# Table 4: the screen under other P values and multiplicity rules
z = R['scan_sensitivity']
rows4 = [('Raw daily values, Spearman', 'raw_values_spearman'), ('Standardized, adjusted, textbook t test', 'parametric_t'),
         ('Standardized, adjusted, circular shift: 1000 random shifts (primary)', 'primary_random_1000'),
         ('Standardized, adjusted, circular shift: every admissible shift', 'exhaustive_shift'),
         ('Standardized, adjusted, phase-randomized surrogates (5000)', 'phase_randomized_5000')]
t4 = ["| p-value | Nominal p < 0.05 | Pass Benjamini–Hochberg | Retained | Pass Benjamini–Yekutieli | Retained |", "|---|---|---|---|---|---|"]
for lab, k in rows4:
    v = z[k]; t4.append(f"| {lab} | {v['nominal_p05']} | {v['bh']} | {v.get('retained_bh', '—')} | {v['by']} | {v.get('retained_by', '—')} |")
open(f"{OUT}/table4_sensitivity.md", "w").write("\n".join(t4) + "\n")
# Table 5: share of low readings by steps and noise in the preceding hour
m = R['reading_models']; cuts = R['reading_context']['noise_cuts']
t5 = [f"| Steps in preceding 60 min | Noise < {cuts[0]:.0f} dBA | {cuts[0]:.0f}–{cuts[1]:.0f} dBA | {cuts[1]:.0f}–{cuts[2]:.0f} dBA | ≥ {cuts[2]:.0f} dBA |", "|---|---|---|---|---|"]
for srow in m['strata']:
    lab = f"< {srow['steps_hi']:.0f}" if srow['steps_lo'] == 0 else (f"≥ {srow['steps_lo']:.0f}" if srow['steps_hi'] is None else f"{srow['steps_lo']:.0f}–{srow['steps_hi'] - 1:.0f}")
    t5.append(f"| {lab} | " + " | ".join(f"{100 * q['share']:.1f}% (n = {q['n']})" for q in srow['by_noise_quartile']) + " |")
open(f"{OUT}/table5_strata.md", "w").write("\n".join(t5) + "\n")
# Table 6: odds ratio of a low reading per 10 dBA, by adjustment and period
t6 = ["| Adjustment | All readings | Before 15 May 2026 | From 15 May 2026 |", "|---|---|---|---|"]
t6.append("| Readings (days) | " + " | ".join(f"{m[k]['n_readings']} ({m[k]['n_days']})" for k in ('all', 'before_sampling_change', 'after_sampling_change')) + " |")
for lab, k in [('None', 'noise'), ('Time of day', 'noise_hour'), ('Time of day + steps in preceding 5 min', 'noise_hour_steps5'),
               ('Time of day + steps in preceding 15 min', 'noise_hour_steps15'), ('Time of day + steps in preceding 60 min', 'noise_hour_steps60')]:
    t6.append(f"| {lab} | " + " | ".join(f"{m[e][k]['odds_ratio_per_10dBA']:.2f} ({m[e][k]['ci'][0]:.2f}–{m[e][k]['ci'][1]:.2f})" for e in ('all', 'before_sampling_change', 'after_sampling_change')) + " |")
open(f"{OUT}/table6_models.md", "w").write("\n".join(t6) + "\n")
for f in ('table2_funnel', 'table3_cross', 'table4_sensitivity', 'table5_strata', 'table6_models'): print(open(f"{OUT}/{f}.md").read())
