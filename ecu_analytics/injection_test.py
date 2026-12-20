"""Validate fuel anomaly detectors by injecting known excess-fuel faults into real haul cycles.

A random 3% of cycles get their fuel multiplied by (1 + delta); each detector must find them.
Detectors: specific-fuel rule (L/km robust z), multiple linear residuals, gradient boosting
residuals (proposed) and Isolation Forest.
"""
import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor, IsolationForest
from ecu_analytics.fuel_model import FEATURES, SEED


def robust_z(r):
    mad = np.median(np.abs(r - np.median(r))) * 1.4826
    return (r - np.median(r)) / mad


def detectors(df, y, z_thr, frac):
    X = df[FEATURES].values
    cv = KFold(10, shuffle=True, random_state=SEED)
    out = {}
    out['Specific fuel rule'] = robust_z(y / df['total_dist_km'].values) > z_thr
    lin = cross_val_predict(make_pipeline(StandardScaler(), LinearRegression()), X, y, cv=cv)
    out['Linear residual'] = robust_z(y - lin) > z_thr
    gb = cross_val_predict(GradientBoostingRegressor(n_estimators=400, learning_rate=0.03, max_depth=3,
                                                     subsample=0.8, random_state=SEED), X, y, cv=cv)
    out['Boosting residual'] = robust_z(y - gb) > z_thr
    Z = np.column_stack([X, y])
    out['Isolation forest'] = IsolationForest(contamination=frac, random_state=SEED).fit_predict(Z) == -1
    return out


def run(df, deltas=(0.10, 0.15, 0.20, 0.30), reps=10, frac=0.03, z_thr=3.5):
    rng = np.random.default_rng(SEED)
    rows = []
    for d in deltas:
        for rep in range(reps):
            y = df['fuel_l'].values.copy()
            idx = rng.choice(len(y), int(round(frac * len(y))), replace=False)
            truth = np.zeros(len(y), bool); truth[idx] = True
            y[idx] *= 1 + d
            for name, flag in detectors(df, y, z_thr, frac).items():
                tp = int((flag & truth).sum()); fp = int((flag & ~truth).sum())
                prec = tp / max(flag.sum(), 1); rec = tp / truth.sum()
                rows.append(dict(delta=d, rep=rep, detector=name, precision=prec, recall=rec,
                                 f1=0 if tp == 0 else 2 * prec * rec / (prec + rec), fp=fp))
        print('delta', d, 'done', flush=True)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    df = pd.read_csv(sys.argv[1], parse_dates=['time'])
    res = run(df)
    res.to_csv(sys.argv[2] + '/injection_raw.csv', index=False)
    summ = res.groupby(['detector', 'delta'])[['precision', 'recall', 'f1', 'fp']].mean().round(3)
    print(summ.to_string())
    summ.reset_index().to_csv(sys.argv[2] + '/injection_summary.csv', index=False)
