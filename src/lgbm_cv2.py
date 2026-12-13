"""LightGBM CV with a pluggable in-fold feature builder and optional in-fold augmentation."""
import gc
import time
import numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from features2 import shuffle_augment


def cv_lgbm2(X, y, fold_id, params, seed, builder, aug=None, only_folds=None,
             max_rounds=15000, patience=100, verbose=True):
    """builder(X_fit, y_fit, X_val) -> (A_fit, [A_val]), learned from the fit rows only.
    aug: None or dict(copies_pos=.., copies_neg=..): shuffled copies added to the 90% fit part ONLY.
    only_folds=[0]: quick check (never log a partial run as a full one)."""
    oof = np.full(len(y), np.nan, dtype=np.float64)
    aucs = []
    best_iters = []
    folds = sorted(np.unique(fold_id)) if only_folds is None else list(only_folds)
    t0 = time.time()
    for k in folds:
        tr_idx, va_idx = np.where(fold_id != k)[0], np.where(fold_id == k)[0]
        A_tr, (A_va,) = builder(X[tr_idx], y[tr_idx], X[va_idx])
        pos_fit, pos_stop = train_test_split(np.arange(len(tr_idx)), test_size=0.1,
                                             stratify=y[tr_idx], random_state=seed + k)
        A_fit, y_fit = A_tr[pos_fit], y[tr_idx][pos_fit]
        A_stop, y_stop = A_tr[pos_stop], y[tr_idx][pos_stop]
        if aug is not None:
            A_fit, y_fit = shuffle_augment(A_fit, y_fit, X.shape[1], aug['copies_pos'],
                                           aug['copies_neg'], seed + 100 + k)
        d_fit = lgb.Dataset(A_fit, y_fit, free_raw_data=True)
        d_stop = lgb.Dataset(A_stop, y_stop, reference=d_fit, free_raw_data=True)
        model = lgb.train({**params, 'seed': seed}, d_fit, num_boost_round=max_rounds,
                          valid_sets=[d_stop], callbacks=[lgb.early_stopping(patience, verbose=False)])
        oof[va_idx] = model.predict(A_va, num_iteration=model.best_iteration)
        aucs.append(roc_auc_score(y[va_idx], oof[va_idx]))
        best_iters.append(int(model.best_iteration))
        capped = model.best_iteration > max_rounds - patience
        rows_fitted = len(y_fit)
        if verbose:
            print(f'  fold {k}: AUC = {aucs[-1]:.5f} | best iteration = {best_iters[-1]}'
                  f'{"  <-- HIT THE ROUND CAP" if capped else ""} | rows fitted = {rows_fitted}'
                  f' | {(time.time() - t0) / 60:.1f} min elapsed')
        del A_tr, A_va, pos_fit, pos_stop, A_fit, y_fit, A_stop, y_stop, d_fit, d_stop, model
        gc.collect()
    return np.array(aucs), oof, time.time() - t0, best_iters
