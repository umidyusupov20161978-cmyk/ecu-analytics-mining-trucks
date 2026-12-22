"""Validate fuel anomaly detectors by injecting known excess-fuel faults into real haul cycles.

Three protocols:
  validation  (detector selection) everything is fitted on the first 70% of the training period and
          faults are injected into the remaining 30% of the training period; the test period is not used.
  cv      (exploratory) faults are injected into a random 3% of all cycles and residuals come from
          10-fold cross-validation, so injected cycles can also appear in training folds.
  chrono  (main) models, residual median and MAD, and detector thresholds are fitted on the first 70%
          of cycles only; faults are injected only into a random 3% of the last 30% of cycles.
Detection is one-sided, z > z_thr, because only excess fuel is injected.
"""
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, IsolationForest
from ecu_analytics.fuel_model import FEATURES, SEED


def regressors():
    return {
        'Boosting residual': lambda: GradientBoostingRegressor(n_estimators=400, learning_rate=0.03, max_depth=3,
                                                               subsample=0.8, random_state=SEED),
        'Random forest residual': lambda: RandomForestRegressor(n_estimators=400, min_samples_leaf=2,
                                                                random_state=SEED, n_jobs=-1),
        'Linear residual': lambda: make_pipeline(StandardScaler(), LinearRegression()),
    }


def med_mad(r):
    med = np.median(r)
    return med, np.median(np.abs(r - med)) * 1.4826


def score(flag, truth):
    tp = int((flag & truth).sum()); fp = int((flag & ~truth).sum())
    prec = tp / max(int(flag.sum()), 1); rec = tp / max(int(truth.sum()), 1)
    return dict(precision=prec, recall=rec, f1=0.0 if tp == 0 else 2 * prec * rec / (prec + rec), fp=fp)


def chrono_detectors_fit(df, train_frac=0.7, frac=0.03):
    """Fit everything on the training period once (it does not depend on the injected faults)."""
    n_tr = int(len(df) * train_frac) if train_frac < 1 else int(train_frac)
    X, y = df[FEATURES].values, df['fuel_l'].values
    cv = KFold(10, shuffle=True, random_state=SEED)
    fitted = {}
    for name, make in regressors().items():
        oof = cross_val_predict(make(), X[:n_tr], y[:n_tr], cv=cv)       # honest residual spread on training data
        m = make().fit(X[:n_tr], y[:n_tr])
        fitted[name] = (m, med_mad(y[:n_tr] - oof))
    spec = y[:n_tr] / df['total_dist_km'].values[:n_tr]
    fitted['Specific fuel rule'] = (None, med_mad(spec))
    Z = np.column_stack([X[:n_tr], y[:n_tr]])
    fitted['Isolation forest'] = (IsolationForest(contamination=frac, random_state=SEED).fit(Z), None)
    return n_tr, fitted


def chrono_flags(df, y, n_tr, fitted, z_thr, n_end=None):
    df = df.iloc[:n_end]; y = y[:n_end]
    X = df[FEATURES].values[n_tr:]; yt = y[n_tr:]
    out = {}
    for name, (m, mm) in fitted.items():
        if name == 'Specific fuel rule':
            med, mad = mm; out[name] = (yt / df['total_dist_km'].values[n_tr:] - med) / mad > z_thr
        elif name == 'Isolation forest':
            out[name] = m.predict(np.column_stack([X, yt])) == -1
        else:
            med, mad = mm; out[name] = (yt - m.predict(X) - med) / mad > z_thr
    return out


def run_chrono(df, deltas=(0.10, 0.15, 0.20, 0.30), reps=10, frac=0.03, z_thr=3.5, validation=False):
    """All detectors are scored on the same injected cycles in every repetition."""
    rng = np.random.default_rng(SEED)
    if validation:                                   # inner split of the training period only
        n_end = int(len(df) * 0.7); df = df.iloc[:n_end].reset_index(drop=True)
        n_tr, fitted = chrono_detectors_fit(df, train_frac=int(n_end * 0.7), frac=frac)
    else:
        n_tr, fitted = chrono_detectors_fit(df, frac=frac)
    n_te = len(df) - n_tr; k = int(round(frac * n_te))
    rows = []
    for d in deltas:
        for rep in range(reps):
            y = df['fuel_l'].values.copy()
            idx = n_tr + rng.choice(n_te, k, replace=False)
            truth = np.zeros(len(y), bool); truth[idx] = True
            y[idx] *= 1 + d
            for name, flag in chrono_flags(df, y, n_tr, fitted, z_thr).items():
                rows.append(dict(protocol='validation' if validation else 'chrono', delta=d, rep=rep, detector=name, **score(flag, truth[n_tr:])))
    return pd.DataFrame(rows), dict(train=n_tr, test=n_te, injected_per_rep=k)


def run_cv(df, deltas=(0.10, 0.15, 0.20, 0.30), reps=10, frac=0.03, z_thr=3.5):
    rng = np.random.default_rng(SEED)
    X = df[FEATURES].values; cv = KFold(10, shuffle=True, random_state=SEED)
    rows = []
    for d in deltas:
        for rep in range(reps):
            y = df['fuel_l'].values.copy()
            idx = rng.choice(len(y), int(round(frac * len(y))), replace=False)
            truth = np.zeros(len(y), bool); truth[idx] = True
            y[idx] *= 1 + d
            flags = {}
            for name, make in regressors().items():
                r = y - cross_val_predict(make(), X, y, cv=cv); med, mad = med_mad(r); flags[name] = (r - med) / mad > z_thr
            spec = y / df['total_dist_km'].values; med, mad = med_mad(spec); flags['Specific fuel rule'] = (spec - med) / mad > z_thr
            flags['Isolation forest'] = IsolationForest(contamination=frac, random_state=SEED).fit_predict(np.column_stack([X, y])) == -1
            for name, flag in flags.items():
                rows.append(dict(protocol='cv', delta=d, rep=rep, detector=name, **score(flag, truth)))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    df = pd.read_csv(sys.argv[1], parse_dates=['time'])
    protocols = sys.argv[3:] or ['validation', 'chrono', 'cv']
    parts = []
    if 'validation' in protocols:
        va, info = run_chrono(df, validation=True); print('validation split', info, flush=True); parts.append(va)
    if 'chrono' in protocols:
        ch, info = run_chrono(df); print('chronological split', info, flush=True); parts.append(ch)
    if 'cv' in protocols:
        parts.append(run_cv(df))
    res = pd.concat(parts)
    res.to_csv(sys.argv[2] + '/injection_raw.csv', index=False)
    summ = res.groupby(['protocol', 'detector', 'delta'])[['precision', 'recall', 'f1', 'fp']].agg(['mean', 'std']).round(3)
    print(summ.to_string())
    summ.columns = ['_'.join(c) for c in summ.columns]
    summ.reset_index().to_csv(sys.argv[2] + '/injection_summary.csv', index=False)
