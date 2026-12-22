"""Haul-cycle fuel model: comparison of regression methods and residual-based anomaly detection."""
import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedKFold, cross_val_predict, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

FEATURES = ['payload_t', 'empty_dist_km', 'loaded_dist_km', 'empty_travel_min', 'loaded_travel_min',
            'empty_stop_min', 'load_min', 'load_stop_min', 'passes', 'shift_count']
SEED = 42


def models():
    return {
        'Linear, distance only': (make_pipeline(LinearRegression()), ['total_dist_km']),
        'Multiple linear': (make_pipeline(StandardScaler(), LinearRegression()), FEATURES),
        'Ridge': (make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25))), FEATURES),
        'k-nearest neighbours': (make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=7, weights='distance')), FEATURES),
        'MLP neural network': (make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-2,
                                                                           max_iter=5000, random_state=SEED)), FEATURES),
        'Random forest': (RandomForestRegressor(n_estimators=400, min_samples_leaf=2, random_state=SEED, n_jobs=-1), FEATURES),
        'Gradient boosting': (GradientBoostingRegressor(n_estimators=400, learning_rate=0.03, max_depth=3,
                                                        subsample=0.8, random_state=SEED), FEATURES),
    }


def metrics(y, p):
    return dict(MAE=mean_absolute_error(y, p), RMSE=mean_squared_error(y, p) ** 0.5, R2=r2_score(y, p),
                MAPE=float(np.mean(np.abs((y - p) / y)) * 100))


def evaluate(df):
    y = df['fuel_l'].values
    res = {}
    rkf = RepeatedKFold(n_splits=10, n_repeats=5, random_state=SEED)
    n_tr = int(len(df) * 0.7)
    for name, (m, cols) in models().items():
        X = df[cols].values
        folds = []
        for tr, te in rkf.split(X):
            m.fit(X[tr], y[tr]); folds.append(metrics(y[te], m.predict(X[te])))
        cv = {k: (float(np.mean([f[k] for f in folds])), float(np.std([f[k] for f in folds]))) for k in folds[0]}
        m.fit(X[:n_tr], y[:n_tr]); chrono = metrics(y[n_tr:], m.predict(X[n_tr:]))
        res[name] = dict(cv=cv, chrono=chrono)
        print(f"{name:24s} CV MAE {cv['MAE'][0]:6.2f}±{cv['MAE'][1]:.2f} RMSE {cv['RMSE'][0]:6.2f} R2 {cv['R2'][0]:.3f}"
              f" | time split MAE {chrono['MAE']:6.2f} RMSE {chrono['RMSE']:6.2f} R2 {chrono['R2']:.3f}")
    return res


def select_model(df, train_frac=0.7, inner_frac=0.7):
    """Model selection inside the training period only.

    The first `train_frac` of cycles form the training period (the last part stays untouched for the
    final test). Inside it, every model is fitted on the first `inner_frac` and scored on the rest
    (chronological validation). The model with the lowest validation MAE is selected.
    """
    n_tr = int(len(df) * train_frac); n_in = int(n_tr * inner_frac)
    y = df['fuel_l'].values
    val = {}
    for name, (m, cols) in models().items():
        X = df[cols].values
        m.fit(X[:n_in], y[:n_in]); val[name] = metrics(y[n_in:n_tr], m.predict(X[n_in:n_tr]))
        print(f"{name:24s} validation MAE {val[name]['MAE']:6.2f} RMSE {val[name]['RMSE']:6.2f} R2 {val[name]['R2']:.3f}")
    best = min(val, key=lambda k: val[k]['MAE'])
    return dict(inner_train=n_in, validation=n_tr - n_in, test=len(df) - n_tr, selected=best, metrics=val)


def importances(df, train_frac=0.7):
    """Normalised permutation importance of gradient boosting, measured on the chronological test set."""
    from sklearn.inspection import permutation_importance
    n_tr = int(len(df) * train_frac)
    X, y = df[FEATURES].values, df['fuel_l'].values
    m = GradientBoostingRegressor(n_estimators=400, learning_rate=0.03, max_depth=3, subsample=0.8, random_state=SEED)
    m.fit(X[:n_tr], y[:n_tr])
    pi = permutation_importance(m, X[n_tr:], y[n_tr:], n_repeats=30, random_state=SEED, scoring='neg_mean_absolute_error')
    imp = np.clip(pi.importances_mean, 0, None)
    return dict(sorted(zip(FEATURES, (imp / imp.sum()).round(4).tolist()), key=lambda t: -t[1]))


def anomalies(df, z_thr=3.5, contamination=0.03):
    """Observed data: out-of-fold residuals of gradient boosting, robust z (median/MAD), two-sided |z| > z_thr.

    Residual = measured fuel - predicted fuel, so z > 0 means excess fuel and z < 0 means less fuel than expected.
    """
    y, X = df['fuel_l'].values, df[FEATURES].values
    m = GradientBoostingRegressor(n_estimators=400, learning_rate=0.03, max_depth=3, subsample=0.8, random_state=SEED)
    pred = cross_val_predict(m, X, y, cv=KFold(10, shuffle=True, random_state=SEED))
    r = y - pred
    mad = np.median(np.abs(r - np.median(r))) * 1.4826
    z = (r - np.median(r)) / mad
    out = df[['time', 'fuel_l', 'payload_t', 'total_dist_km']].copy()
    out['pred_l'], out['resid_l'], out['robust_z'] = pred, r, z
    out['flag_residual'] = np.abs(z) > z_thr
    out['flag_excess'] = z > z_thr
    iso = IsolationForest(contamination=contamination, random_state=SEED).fit(df[FEATURES + ['fuel_l']].values)
    out['flag_iforest'] = iso.predict(df[FEATURES + ['fuel_l']].values) == -1
    return out


if __name__ == '__main__':
    df = pd.read_csv(sys.argv[1], parse_dates=['time'])
    assert df[FEATURES + ['fuel_l', 'total_dist_km']].notna().all().all(), 'missing values'
    res = evaluate(df)
    sel = select_model(df); print('selected on validation:', sel['selected'], sel['inner_train'], sel['validation'], sel['test'])
    imp = importances(df); print('permutation importance', {k: round(v, 3) for k, v in imp.items()})
    an = anomalies(df); an.to_csv(sys.argv[2] + '/fuel_anomalies.csv', index=False)
    pos = an[an.flag_residual & (an.resid_l > 0)]; neg = an[an.flag_residual & (an.resid_l < 0)]
    summary = dict(flagged=int(an.flag_residual.sum()), excess=int(len(pos)), deficit=int(len(neg)),
                   excess_residual_sum_l=round(float(pos.resid_l.sum()), 1), deficit_residual_sum_l=round(float(neg.resid_l.sum()), 1),
                   iforest_flags=int(an.flag_iforest.sum()), both=int((an.flag_residual & an.flag_iforest).sum()))
    print(summary)
    json.dump(dict(models=res, selection=sel, importance_test_set=imp, anomalies_observed=summary), open(sys.argv[2] + '/fuel_models.json', 'w'), indent=1)
