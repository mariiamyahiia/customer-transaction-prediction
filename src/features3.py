"""Label-free in-fold features: 'not-unique' values and rounded-value counts (+ unique-aware Naive Bayes)."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.naive_bayes import CategoricalNB


def _counts(fit_col, apply_cols):
    """Occurrences of each value among the FIT rows. Fit rows: leave-one-out (count - 1)."""
    vals, inv, cnt = np.unique(fit_col, return_inverse=True, return_counts=True)
    c_fit = cnt[inv] - 1
    c_app = []
    for a in apply_cols:
        idx = np.searchsorted(vals, a)
        idx[idx == len(vals)] = len(vals) - 1
        c_app.append(np.where(vals[idx] == a, cnt[idx], 0))
    return c_fit, c_app


def build_b3(X_fit, y_fit, *X_apply, decimals=None):
    """Columns: [raw d | not-unique d] (+ [rounded-value count d] if decimals is not None).
    LABEL-FREE: y_fit is ignored (kept so builders are interchangeable).
    not-unique = raw value, except values no other fit row shares -> fit-column mean."""
    n, d = X_fit.shape
    nf = 3 if decimals is not None else 2
    A_fit = np.empty((n, nf * d), dtype=np.float32)
    A_app = [np.empty((len(A), nf * d), dtype=np.float32) for A in X_apply]
    for j in range(d):
        mean_j = X_fit[:, j].mean()
        c_fit, c_app = _counts(X_fit[:, j], [A[:, j] for A in X_apply])
        A_fit[:, j] = X_fit[:, j]
        A_fit[:, d + j] = np.where(c_fit == 0, mean_j, X_fit[:, j])
        for A, M, c in zip(X_apply, A_app, c_app):
            M[:, j] = A[:, j]
            M[:, d + j] = np.where(c == 0, mean_j, A[:, j])
        if decimals is not None:
            cr_fit, cr_app = _counts(np.round(X_fit[:, j], decimals),
                                     [np.round(A[:, j], decimals) for A in X_apply])
            A_fit[:, 2 * d + j] = cr_fit
            for M, c in zip(A_app, cr_app):
                M[:, 2 * d + j] = c
    return A_fit, A_app


class UniqueAwareNB(BaseEstimator, ClassifierMixin):
    """Binned Naive Bayes (Lecture 8, option 1) with one extra bin per feature for
    'this value is unique among the fit rows'. Bin edges come from the REPEATED fit values only."""
    def __init__(self, n_bins=20, alpha=1.0):
        self.n_bins = n_bins
        self.alpha = alpha

    def _codes(self, X, fit):
        n, d = X.shape
        C = np.empty((n, d), dtype=np.int16)
        for j in range(d):
            if fit:
                vals, inv, cnt = np.unique(X[:, j], return_inverse=True, return_counts=True)
                uniq = (cnt[inv] - 1) == 0                      # leave-one-out uniqueness
            else:
                vals = self.vals_[j]
                idx = np.searchsorted(vals, X[:, j]); idx[idx == len(vals)] = len(vals) - 1
                uniq = ~(vals[idx] == X[:, j])                  # not seen among fit rows
            if fit:
                rep = X[~uniq, j]
                qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
                self.edges_[j] = np.unique(np.quantile(rep, qs)) if len(rep) else np.array([])
                self.vals_[j] = vals
            C[:, j] = np.where(uniq, self.n_bins, np.searchsorted(self.edges_[j], X[:, j]))
        return C

    def fit(self, X, y):
        d = X.shape[1]
        self.edges_, self.vals_ = [None] * d, [None] * d
        self.nb_ = CategoricalNB(alpha=self.alpha, min_categories=self.n_bins + 1).fit(self._codes(X, True), y)
        self.classes_ = self.nb_.classes_
        return self

    def predict_log_proba(self, X):
        return self.nb_.predict_log_proba(self._codes(X, False))

    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))
