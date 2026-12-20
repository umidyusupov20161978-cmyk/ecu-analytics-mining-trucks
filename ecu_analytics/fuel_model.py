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


def importances(df):
    m = GradientBoostingRegressor(n_estimators=400, learning_rate=0.03, max_depth=3, subsample=0.8, random_state=SEED)
    from sklearn.inspection import permutation_importance
    X, y = df[FEATURES].values, df['fuel_l'].values
    m.fit(X, y)
    pi = permutation_importance(m, X, y, n_repeats=20, random_state=SEED)
    return dict(sorted(zip(FEATURES, pi.importances_mean / pi.importances_mean.sum()), key=lambda t: -t[1]))


def anomalies(df, z_thr=3.5, contamination=0.03):
    """Out-of-fold residuals of the best model, scored with a robust z (median/MAD)."""
    y, X = df['fuel_l'].values, df[FEATURES].values
    m = GradientBoostingRegressor(n_estimators=400, learning_rate=0.03, max_depth=3, subsample=0.8, random_state=SEED)
    pred = cross_val_predict(m, X, y, cv=KFold(10, shuffle=True, random_state=SEED))
    r = y - pred
    mad = np.median(np.abs(r - np.median(r))) * 1.4826
    z = (r - np.median(r)) / mad
    out = df[['time', 'fuel_l', 'payload_t', 'total_dist_km']].copy()
    out['pred_l'], out['resid_l'], out['robust_z'] = pred, r, z
    out['flag_residual'] = np.abs(z) > z_thr
    iso = IsolationForest(contamination=contamination, random_state=SEED).fit(df[FEATURES + ['fuel_l']].values)
    out['flag_iforest'] = iso.predict(df[FEATURES + ['fuel_l']].values) == -1
    return out


if __name__ == '__main__':
    df = pd.read_csv(sys.argv[1], parse_dates=['time'])
    res = evaluate(df)
    imp = importances(df); print('permutation importance', {k: round(v, 3) for k, v in imp.items()})
    an = anomalies(df); an.to_csv(sys.argv[2] + '/fuel_anomalies.csv', index=False)
    print('residual flags', int(an.flag_residual.sum()), 'iforest flags', int(an.flag_iforest.sum()),
          'both', int((an.flag_residual & an.flag_iforest).sum()))
    json.dump(dict(models=res, importance=imp), open(sys.argv[2] + '/fuel_models.json', 'w'), indent=1)
