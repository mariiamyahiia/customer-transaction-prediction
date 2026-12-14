"""2nd-place idea in course terms: Naive Bayes whose per-feature likelihood is a SHARED learned model
on 'unpivoted' (row, feature) cells. Row score = sum of per-cell log likelihood ratios."""
import numpy as np
import lightgbm as lgb
from features3 import _counts


def cell_features(X_fit, y_fit, *X_apply, decimals=1):
    n, d = X_fit.shape
    y_fit = np.asarray(y_fit)
    mu, sd = X_fit.mean(0), X_fit.std(0) + 1e-9
    ranks = X_fit.argsort(0).argsort(0)
    npos, nneg = y_fit.sum(), len(y_fit) - y_fit.sum()
    auc = (ranks[y_fit == 1].sum(0) - npos * (npos - 1) / 2) / (npos * nneg)   # per-feature AUC (fit rows)
    sign = np.where(auc >= 0.5, 1.0, -1.0)                                      # orient all features alike
    zmat = lambda M: ((M - mu) / sd * sign).astype(np.float32)
    outs_fit = [zmat(X_fit), np.empty((n, d), np.float32), np.empty((n, d), np.float32)]
    outs_app = [[zmat(A), np.empty((len(A), d), np.float32), np.empty((len(A), d), np.float32)] for A in X_apply]
    for j in range(d):
        c_fit, c_app = _counts(X_fit[:, j], [A[:, j] for A in X_apply])
        r_fit, r_app = _counts(np.round(X_fit[:, j], decimals), [np.round(A[:, j], decimals) for A in X_apply])
        outs_fit[1][:, j], outs_fit[2][:, j] = c_fit, r_fit
        for o, c, r in zip(outs_app, c_app, r_app):
            o[1][:, j], o[2][:, j] = c, r
    return outs_fit, outs_app


def unpivot(parts, d):
    """Cells as rows: [z, count, rounded count, feature id]. Row i's cells are contiguous."""
    cols = [p.reshape(-1) for p in parts]
    fid = np.tile(np.arange(d, dtype=np.float32), parts[0].shape[0])
    return np.stack(cols + [fid], axis=1)


def fit_predict_shared(X_fit, y_fit, X_val, params, seed, row_frac=0.25, rounds=800, patience=50, decimals=1):
    rng = np.random.RandomState(seed)
    n, d = X_fit.shape
    outs_fit, (outs_val,) = cell_features(X_fit, y_fit, X_val, decimals=decimals)
    rows = rng.permutation(n)[:int(n * row_frac)]
    cut = int(len(rows) * 0.9)
    r_fit, r_stop = rows[:cut], rows[cut:]                       # early stopping on held-out ROWS
    cells = lambda r: (unpivot([o[r] for o in outs_fit], d), np.repeat(y_fit[r], d))
    A_fit, t_fit = cells(r_fit); A_stop, t_stop = cells(r_stop)
    d_fit = lgb.Dataset(A_fit, t_fit, categorical_feature=[3])
    d_stop = lgb.Dataset(A_stop, t_stop, reference=d_fit)
    m = lgb.train({**params, 'seed': seed}, d_fit, num_boost_round=rounds, valid_sets=[d_stop],
                  callbacks=[lgb.early_stopping(patience, verbose=False)])
    p = np.clip(m.predict(unpivot(outs_val, d), num_iteration=m.best_iteration).reshape(len(X_val), d), 1e-6, 1 - 1e-6)
    prior = y_fit.mean()
    llr = np.log(p / (1 - p)) - np.log(prior / (1 - prior))     # = log of (9p/(1-p)) when prior = 0.1
    return llr.sum(axis=1), m.best_iteration
