"""Stream an Apple Health export (export.xml) into the raw series the analysis needs.

Usage: python extract.py <export.xml> <out.pkl>

Only line-level scanning is used (no DOM), so a multi-GB export parses in seconds.
Everything is kept in local time as written by Apple Health (the export carries
the device's UTC offset; the first 19 characters are local wall-clock time).
"""
import re, sys, pickle, collections
from datetime import datetime

ATTR = re.compile(r'(\w+)="([^"]*)"')
P = lambda s: datetime.strptime(s[:19], "%Y-%m-%d %H:%M:%S")
PREFIX = '<Record type="HKQuantityTypeIdentifier'

DAILY_MEDIAN = {'RestingHeartRate': 'rhr', 'WalkingHeartRateAverage': 'walkHR', 'OxygenSaturation': 'spo2',
                'WalkingSpeed': 'walkSpeed', 'WalkingStepLength': 'stepLen', 'WalkingDoubleSupportPercentage': 'doubleSupport',
                'WalkingAsymmetryPercentage': 'asym', 'StairAscentSpeed': 'stairUp', 'VO2Max': 'vo2'}
DAILY_SUM = {'AppleExerciseTime': 'exercise', 'AppleStandTime': 'stand', 'FlightsClimbed': 'flights', 'TimeInDaylight': 'daylight'}


def main(src, dst):
    out = dict(hrv=[], env=[], phones=[], steps=[], workouts=[], mindful=[], sleep=[], af_burden=[], body_mass=[],
               daily_median=collections.defaultdict(lambda: collections.defaultdict(list)),
               daily_sum=collections.defaultdict(lambda: collections.defaultdict(float)),
               export_date=None)
    cur = None
    with open(src, encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.lstrip()
            if cur is not None:                       # inside a multi-line HRV record
                if s.startswith('<InstantaneousBeatsPerMinute'):
                    cur['bpm'].append(float(dict(ATTR.findall(s))['bpm']))
                elif s.startswith('</Record>'):
                    out['hrv'].append(cur); cur = None
                continue
            if s.startswith('<ExportDate'):
                out['export_date'] = dict(ATTR.findall(s))['value']
            elif s.startswith('<Workout '):
                a = dict(ATTR.findall(s))
                out['workouts'].append((P(a['startDate']), P(a['endDate']), a.get('workoutActivityType', '')[21:]))
            elif s.startswith('<Record type="HKCategoryTypeIdentifierMindfulSession"'):
                a = dict(ATTR.findall(s)); out['mindful'].append((P(a['startDate']), P(a['endDate'])))
            elif s.startswith('<Record type="HKCategoryTypeIdentifierSleepAnalysis"') and 'Asleep' in s and 'Watch' in s:
                a = dict(ATTR.findall(s)); out['sleep'].append((P(a['startDate']), P(a['endDate'])))
            elif s.startswith(PREFIX):
                t = s[len(PREFIX):s.index('"', len(PREFIX))]
                if t == 'HeartRateVariabilitySDNN':
                    a = dict(ATTR.findall(s))
                    hw = re.search(r'hardware:([^,]*,?\d*)', a.get('device', ''))
                    cur = dict(start=P(a['startDate']), end=P(a['endDate']), sdnn=float(a['value']), bpm=[],
                               hardware=hw.group(1) if hw else None, os=a.get('sourceVersion'))
                    if s.rstrip().endswith('/>'):
                        out['hrv'].append(cur); cur = None
                elif t == 'EnvironmentalAudioExposure':
                    a = dict(ATTR.findall(s)); out['env'].append((P(a['startDate']), P(a['endDate']), float(a['value'])))
                elif t == 'HeadphoneAudioExposure':
                    a = dict(ATTR.findall(s)); out['phones'].append((P(a['startDate']), P(a['endDate']), float(a['value'])))
                elif t == 'StepCount':
                    if 'Watch' not in s:              # Watch steps only: iPhone steps overlap them
                        continue
                    a = dict(ATTR.findall(s)); out['steps'].append((P(a['startDate']), P(a['endDate']), float(a['value'])))
                elif t == 'AtrialFibrillationBurden':      # weekly estimate, written only while AFib History is on
                    a = dict(ATTR.findall(s)); v = float(a['value'])
                    out['af_burden'].append((P(a['startDate']), P(a['endDate']), v * 100 if v <= 1 else v))
                elif t == 'BodyMass':
                    a = dict(ATTR.findall(s)); out['body_mass'].append((P(a['startDate']), float(a['value']), a.get('unit', '')))
                elif t in DAILY_MEDIAN:
                    a = dict(ATTR.findall(s)); v = float(a['value'])
                    if t == 'OxygenSaturation' and v <= 1: v *= 100
                    out['daily_median'][DAILY_MEDIAN[t]][a['startDate'][:10]].append(v)
                elif t in DAILY_SUM:
                    a = dict(ATTR.findall(s)); out['daily_sum'][DAILY_SUM[t]][a['startDate'][:10]] += float(a['value'])
    for k in ('hrv', 'env', 'phones', 'steps', 'workouts', 'mindful', 'sleep', 'af_burden', 'body_mass'):
        out[k].sort(key=lambda r: r['start'] if isinstance(r, dict) else r[0])
    out['daily_median'] = {k: {d: sorted(v)[len(v) // 2] if len(v) % 2 else sum(sorted(v)[len(v)//2-1:len(v)//2+1]) / 2
                               for d, v in dd.items()} for k, dd in out['daily_median'].items()}
    out['daily_sum'] = {k: dict(dd) for k, dd in out['daily_sum'].items()}
    pickle.dump(out, open(dst, "wb"))
    print(f"export date {out['export_date']}; HRV {len(out['hrv'])}; env {len(out['env'])}; phones {len(out['phones'])}; "
          f"steps {len(out['steps'])}; workouts {len(out['workouts'])}; mindful {len(out['mindful'])}; sleep segs {len(out['sleep'])}; "
          f"AF-burden weeks {len(out['af_burden'])}; body-mass entries {len(out['body_mass'])}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
