"""Tier B2: neighbour-label features learned from FIT rows only, plus in-fold shuffle augmentation."""
import numpy as np


def _status(n_other, p_other):
    neg = n_other - p_other
    s = np.full(len(n_other), 2, dtype=np.int8)          # 2 = mixed
    s[n_other == 0] = 0                                  # 0 = unique
    s[(n_other > 0) & (p_other == 0)] = 1                # 1 = neighbours all negative
    s[(n_other > 0) & (neg == 0)] = 3                    # 3 = neighbours all positive
    return s


def dup_label_features(X_fit, y_fit, *X_apply):
    """For each column and row: look at the OTHER fit rows with exactly the same value.
    Fit rows exclude themselves (leave-one-out); X_apply rows (held-out fold or test) see all fit rows.
    Returns (S_fit, N_fit, [S_apply...], [N_apply...]); S = status 0-3 (int8),
    N = 'not-unique' value (raw value; unique values replaced by the fit-row column mean)."""
    n, d = X_fit.shape
    y_fit = np.asarray(y_fit).astype(np.int64)
    S_fit = np.zeros((n, d), dtype=np.int8)
    N_fit = np.empty((n, d), dtype=np.float32)
    S_app = [np.zeros((len(A), d), dtype=np.int8) for A in X_apply]
    N_app = [np.empty((len(A), d), dtype=np.float32) for A in X_apply]
    for j in range(d):
        vals, inv = np.unique(X_fit[:, j], return_inverse=True)
        tot = np.bincount(inv, minlength=len(vals))
        pos = np.bincount(inv, weights=y_fit, minlength=len(vals)).astype(np.int64)
        mean_j = X_fit[:, j].mean()
        S_fit[:, j] = _status(tot[inv] - 1, pos[inv] - y_fit)
        N_fit[:, j] = np.where(S_fit[:, j] == 0, mean_j, X_fit[:, j])
        for A, S, N in zip(X_apply, S_app, N_app):
            idx = np.searchsorted(vals, A[:, j])
            idx[idx == len(vals)] = len(vals) - 1
            hit = vals[idx] == A[:, j]
            S[:, j] = _status(np.where(hit, tot[idx], 0), np.where(hit, pos[idx], 0))
            N[:, j] = np.where(S[:, j] == 0, mean_j, A[:, j])
    return S_fit, N_fit, S_app, N_app


def build_b2(X_fit, y_fit, *X_apply):
    """Column groups in this order: [raw d | status d | not-unique d], all float32."""
    S_fit, N_fit, S_app, N_app = dup_label_features(X_fit, y_fit, *X_apply)
    A_fit = np.hstack([X_fit.astype(np.float32), S_fit.astype(np.float32), N_fit])
    A_app = [np.hstack([A.astype(np.float32), S.astype(np.float32), N])
             for A, S, N in zip(X_apply, S_app, N_app)]
    return A_fit, A_app


def shuffle_augment(A, y, d, copies_pos, copies_neg, seed):
    """Append shuffled copies of the rows. For each raw feature j, its column group
    (raw, status, not-unique) is permuted TOGETHER, independently across features, within a class."""
    rng = np.random.RandomState(seed)
    groups = A.shape[1] // d
    out_A, out_y = [A], [y]
    for cls, copies in ((1, copies_pos), (0, copies_neg)):
        idx = np.where(y == cls)[0]
        for _ in range(copies):
            B = A[idx].copy()
            for j in range(d):
                cols = [j + g * d for g in range(groups)]
                B[:, cols] = A[:, cols][idx[rng.permutation(len(idx))]]
            out_A.append(B)
            out_y.append(np.full(len(idx), cls, dtype=y.dtype))
    return np.vstack(out_A), np.concatenate(out_y)
