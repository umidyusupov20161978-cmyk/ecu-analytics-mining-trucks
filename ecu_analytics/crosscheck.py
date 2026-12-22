"""Cross-check of flagged haul cycles against MineStar Health events of the same truck and period.

For every cycle the window [start - pad, start + cycle duration + pad] is searched for logged events.
The share of flagged and non-flagged cycles with at least one event is compared.
"""
import sys
import json
import pandas as pd


def crosscheck(cycles, anomalies, events, pads=(0, 30)):
    c = cycles.merge(anomalies[['time', 'flag_residual', 'resid_l']], on='time')
    no796 = ~events['system_code'].str.contains('CID 796 ')
    out = {}
    for pad in pads:
        s = c['time'] - pd.Timedelta(minutes=pad)
        t = c['time'] + pd.to_timedelta(c['cycle_min'] + pad, unit='min')
        n_any = [int(((events.time >= a) & (events.time <= b)).sum()) for a, b in zip(s, t)]
        n_x = [int(((events.time >= a) & (events.time <= b) & no796).sum()) for a, b in zip(s, t)]
        c['n_any'], c['n_no796'] = n_any, n_x
        res = {}
        for name, m in [('flagged', c.flag_residual), ('flagged_excess', c.flag_residual & (c.resid_l > 0)),
                        ('not_flagged', ~c.flag_residual)]:
            g = c[m]
            res[name] = dict(cycles=int(len(g)), with_event=int((g.n_any > 0).sum()),
                             with_event_pct=round(100 * float((g.n_any > 0).mean()), 1),
                             with_event_excl_CID796=int((g.n_no796 > 0).sum()))
        out[f'pad_{pad}min'] = res
    return out


if __name__ == '__main__':
    cyc = pd.read_csv(sys.argv[1], parse_dates=['time'])
    an = pd.read_csv(sys.argv[2], parse_dates=['time'])
    ev = pd.read_csv(sys.argv[3], parse_dates=['time'])
    out = crosscheck(cyc, an, ev)
    print(json.dumps(out, indent=1))
    json.dump(out, open(sys.argv[4] + '/crosscheck.json', 'w'), indent=1)
