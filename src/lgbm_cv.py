"""LightGBM cross-validation with early stopping (shared by Stages 6-8)."""
import time
import numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from features import freq_features

BASE_PARAMS = dict(
    objective='binary', metric='auc',
    learning_rate=0.1, min_child_samples=100,
    feature_fraction=0.3, bagging_fraction=0.8, bagging_freq=1,
    lambda_l2=1.0, verbose=-1,
    deterministic=True, force_row_wise=True,
)


def cv_lgbm(X, y, fold_id, params, seed, use_freq=False, extra=None,
            max_rounds=3000, patience=100, verbose=True):
    """5-fold CV. Early stopping uses an inner 10% split of each training part;
    the held-out fold is only used for the final prediction.
    use_freq -> append in-fold leave-one-out count features (Tier B).
    extra    -> optional precomputed, label-free columns appended as they are."""
    oof = np.zeros(len(y)); aucs = []; best_iters = []
    t0 = time.time()
    for k in sorted(np.unique(fold_id)):
        tr_idx = np.where(fold_id != k)[0]
        va_idx = np.where(fold_id == k)[0]
        A_tr, A_va = X[tr_idx], X[va_idx]
        if use_freq:
            F_tr, (F_va,) = freq_features(A_tr, A_va)
            A_tr, A_va = np.hstack([A_tr, F_tr]), np.hstack([A_va, F_va])
        if extra is not None:
            A_tr, A_va = np.hstack([A_tr, extra[tr_idx]]), np.hstack([A_va, extra[va_idx]])
        pos_fit, pos_stop = train_test_split(
            np.arange(len(tr_idx)), test_size=0.1, stratify=y[tr_idx], random_state=seed + k)
        d_fit = lgb.Dataset(A_tr[pos_fit], y[tr_idx][pos_fit])
        d_stop = lgb.Dataset(A_tr[pos_stop], y[tr_idx][pos_stop], reference=d_fit)
        model = lgb.train({**params, 'seed': seed}, d_fit, num_boost_round=max_rounds,
                          valid_sets=[d_stop],
                          callbacks=[lgb.early_stopping(patience, verbose=False)])
        oof[va_idx] = model.predict(A_va, num_iteration=model.best_iteration)
        aucs.append(roc_auc_score(y[va_idx], oof[va_idx]))
        best_iters.append(int(model.best_iteration))
        if verbose:
            print(f'  fold {k}: AUC = {aucs[-1]:.5f} | best iteration = {best_iters[-1]} '
                  f'| {(time.time() - t0) / 60:.1f} min elapsed')
    if max(best_iters) >= max_rounds - 1:
        print('  WARNING: early stopping never triggered in some fold; raise max_rounds')
    return np.array(aucs), oof, time.time() - t0, best_iters
