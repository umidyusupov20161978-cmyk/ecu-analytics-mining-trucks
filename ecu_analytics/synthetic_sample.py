"""Write a small synthetic dataset with the same schema as the parsed ECM exports.

The values are generated, not copied from the mine data, so the pipeline can be run without the
confidential exports. Results on this sample do not reproduce the numbers in the paper.
"""
import sys
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)


def cycles(n=300):
    t0 = pd.Timestamp('2024-01-01 00:00:00')
    rows, t, smh, shift = [], t0, 1000.0, 0
    for _ in range(n):
        ed, ld = rng.uniform(1, 12), rng.uniform(1, 9)
        et, lt = ed * rng.uniform(1.5, 3.5), ld * rng.uniform(2.0, 4.5)
        es, lm, ls = rng.exponential(3), rng.uniform(2, 6), rng.exponential(4)
        pay, passes = rng.normal(175, 15), int(rng.integers(3, 7))
        cyc = et + lt + es + lm + ls
        fuel = 5 + 0.25 * et + 3.6 * lt + 0.4 * ed + 1.2 * ld + 0.03 * pay * ld / 5 + rng.normal(0, 4)
        rows.append(dict(smh=round(smh, 2), payload_t=round(pay, 1), empty_travel_min=et, empty_dist_km=round(ed, 2),
                         empty_stop_min=es, load_min=lm, load_stop_min=ls, loaded_travel_min=lt,
                         loaded_dist_km=round(ld, 2), cycle_min=round(cyc, 2), total_dist_km=round(ed + ld, 2),
                         passes=passes, shift_count=shift, fuel_l=round(max(fuel, 10), 2), time=t))
        t += pd.Timedelta(minutes=cyc); smh += cyc / 60; shift = (shift + 1) % 20
    return pd.DataFrame(rows)


def events(t0='2024-01-01', days=10):
    src = [('MID 36 - CID 41 - FMI 4', 'Sensor supply voltage low', 'c41-4', 2),
           ('MID 36 - CID 100 - FMI 1', 'Engine oil pressure low', 'c100-1', 3),
           ('MID 49 - EID 888', 'Coolant Lvl-VIMS', 'e888(2)', 2)]
    rows = []
    for _ in range(40):
        sc, d, c, lvl = src[rng.integers(len(src))]
        t = pd.Timestamp(t0) + pd.Timedelta(minutes=float(rng.uniform(0, days * 1440)))
        burst = int(rng.integers(1, 15))
        for _ in range(burst):
            rows.append(dict(time=t.floor('s'), smh=0.0, code=c, description=d, system_code=sc, level=lvl))
            t += pd.Timedelta(seconds=float(rng.exponential(40)))
    return pd.DataFrame(rows).sort_values('time').reset_index(drop=True)


def codes():
    return pd.DataFrame([dict(truck='TRUCK01', module='Engine', kind='D', code='41-4', description='Sensor supply voltage low',
                              occurrences=3, first_h=1200, last_h=1500, clock_h=4000),
                         dict(truck='TRUCK01', module='Engine', kind='D', code='100-1', description='Engine oil pressure low',
                              occurrences=1, first_h=1200, last_h=1500, clock_h=4000),
                         dict(truck='TRUCK01', module='Transmission', kind='E', code='E0177', description='High oil temperature',
                              occurrences=2, first_h=2100, last_h=2400, clock_h=3900)])


if __name__ == '__main__':
    out = sys.argv[1]
    cycles().to_csv(f'{out}/cycles.csv', index=False)
    events().to_csv(f'{out}/events.csv', index=False)
    codes().to_csv(f'{out}/codes.csv', index=False)
