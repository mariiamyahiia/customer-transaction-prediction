"""Tier B features: leave-one-out value-frequency (count) features."""
import numpy as np


def freq_features(X_fit, *X_apply):
    """For every column, count how often each value occurs among the FIT rows.

    - Fit rows get a leave-one-out count: (occurrences among fit rows) - 1,
      so a row never counts itself.
    - Rows in X_apply (held-out fold, or test set) get the plain count among
      the fit rows (0 if the value never occurs there).

    Returns (F_fit, [F_apply_1, F_apply_2, ...]) as float32 arrays.
    Only the fit rows are ever used to learn counts: no leakage."""
    n, d = X_fit.shape
    F_fit = np.empty((n, d), dtype=np.float32)
    F_apply = [np.empty((len(A), d), dtype=np.float32) for A in X_apply]
    for j in range(d):
        vals, inv, cnt = np.unique(X_fit[:, j], return_inverse=True, return_counts=True)
        F_fit[:, j] = cnt[inv] - 1
        for A, F in zip(X_apply, F_apply):
            pos = np.searchsorted(vals, A[:, j])
            pos[pos == len(vals)] = len(vals) - 1          # guard: value larger than any fit value
            hit = vals[pos] == A[:, j]                      # exact match only
            F[:, j] = np.where(hit, cnt[pos], 0)
    return F_fit, F_apply
