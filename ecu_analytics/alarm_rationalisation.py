"""Rationalisation of ECM event streams and status-report code lists.

Methods compared on the same event stream:
  raw            every logged event is shown to the operator / planner
  delay_timer    conventional repeat suppression: an event is shown only if the same code
                 was silent for at least `td` seconds (ISA-18.2 style off-delay)
  episodes       proposed method: events of one source (MID + CID, or VIMS parameter) are merged
                 into episodes separated by gaps longer than `gap`; an episode is shown once when
                 it opens and again only if its severity level rises; episodes whose rate exceeds
                 `chatter_rate` per hour are tagged as intermittent circuits.
"""
import re
import sys
import json
import numpy as np
import pandas as pd


def source_key(row):
    """MID+CID for diagnostic codes; VIMS parameter name for VIMS event IDs."""
    m = re.search(r'MID (\d+) - CID (\d+)', row['system_code'])
    if m:
        return f'MID{m.group(1)}-CID{m.group(2)}'
    param = row['description'].split('-')[0].strip()
    m2 = re.search(r'MID (\d+)', row['system_code'])
    return f'MID{m2.group(1)}-{param}'


def raw(ev):
    return ev.assign(shown=True)


def delay_timer(ev, td=60):
    ev = ev.copy(); ev['shown'] = False
    last = {}
    for i, r in ev.iterrows():
        k = r['code']
        if k not in last or (r['time'] - last[k]).total_seconds() >= td:
            ev.at[i, 'shown'] = True
        last[k] = r['time']
    return ev


def episodes(ev, gap='30min', chatter_rate=20.0):
    ev = ev.copy()
    ev['source'] = ev.apply(source_key, axis=1)
    ev['shown'] = False
    eps = []
    for src, g in ev.groupby('source', sort=False):
        g = g.sort_values('time')
        new = g['time'].diff() > pd.Timedelta(gap)
        epi = new.cumsum()
        for _, e in g.groupby(epi):
            max_lvl = 0
            for i, r in e.iterrows():
                if r['level'] > max_lvl:          # opening or escalation
                    ev.at[i, 'shown'] = True
                    max_lvl = r['level']
            dur_h = max((e['time'].iloc[-1] - e['time'].iloc[0]).total_seconds() / 3600, 1 / 60)
            rate = len(e) / dur_h if len(e) > 1 else 0.0
            eps.append(dict(source=src, start=e['time'].iloc[0], end=e['time'].iloc[-1], n=len(e),
                            max_level=int(e['level'].max()), rate_per_h=round(rate, 1),
                            intermittent=bool(len(e) >= 10 and rate >= chatter_rate)))
    return ev, pd.DataFrame(eps).sort_values('start').reset_index(drop=True)


def kpis(ev, all_ev):
    all_ev = all_ev.copy(); all_ev['source'] = all_ev.apply(source_key, axis=1)
    ev = ev.copy(); ev['source'] = all_ev['source']
    s = ev[ev['shown']]
    per10 = s.set_index('time').resample('10min').size()
    first_l3 = all_ev[all_ev['level'] >= 3].groupby('source')['time'].min()
    shown_l3 = s[s['level'] >= 3].groupby('source')['time'].min()
    missed_l3 = int(sum(1 for c in first_l3.index if c not in shown_l3.index))
    delay_l3 = float(max([(shown_l3[c] - first_l3[c]).total_seconds() for c in shown_l3.index], default=0))
    chatter = s.groupby('code')['time'].apply(lambda t: int((t.diff().dt.total_seconds() < 60).sum()))
    return dict(shown=int(len(s)), reduction_pct=round(100 * (1 - len(s) / len(all_ev)), 1),
                peak_per_10min=int(per10.max()), flood_intervals=int((per10 > 10).sum()),
                flood_time_pct=round(100 * (per10 > 10).mean(), 2),
                chattering_repeats=int(chatter.sum()), distinct_sources_kept=int(s['source'].nunique()),
                distinct_sources_total=int(all_ev['source'].nunique()), level3_missed=missed_l3,
                level3_max_delay_s=delay_l3)


def group_psr(codes):
    """Merge status-report codes of one module that share first and last hour (common cause)."""
    g = codes.groupby(['truck', 'module', 'first_h', 'last_h'])
    groups = g.size().rename('n_codes').reset_index()
    return groups, dict(records=int(len(codes)), groups=int(len(groups)),
                        multi_code_groups=groups[groups.n_codes >= 3].to_dict('records'))


if __name__ == '__main__':
    ev = pd.read_csv(sys.argv[1], parse_dates=['time'])
    out = {}
    out['raw'] = kpis(raw(ev), ev)
    for td in (60, 300, 1800):
        out[f'delay_timer_{td}s'] = kpis(delay_timer(ev, td), ev)
    e2, eps = episodes(ev)
    out['episodes'] = kpis(e2, ev)
    eps.to_csv(sys.argv[3] + '/episodes.csv', index=False)
    print(pd.DataFrame(out).T.to_string())
    print(eps.sort_values('n', ascending=False).head(12).to_string())
    codes = pd.read_csv(sys.argv[2])
    groups, gs = group_psr(codes)
    print('PSR', gs['records'], 'records ->', gs['groups'], 'groups; multi', [(d['truck'], d['module'], d['first_h'], d['n_codes']) for d in gs['multi_code_groups']])
    out['psr_grouping'] = gs
    json.dump(out, open(sys.argv[3] + '/alarm_kpis.json', 'w'), indent=1, default=str)
