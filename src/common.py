"""Shared utilities for the Santander project: validation, logging, submission."""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

N_SPLITS = 5


def make_folds(y, seed, n_splits=N_SPLITS):
    """Fold id (0..n_splits-1) for every training row, stratified by the target."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_id = np.full(len(y), -1, dtype=int)
    for k, (_, val_idx) in enumerate(skf.split(np.zeros(len(y)), y)):
        fold_id[val_idx] = k
    return fold_id


def default_score(model, X):
    """Ranking score for class 1 (higher = more likely positive)."""
    return model.predict_proba(X)[:, 1]


def evaluate_cv(model, X, y, fold_id, score_fn=default_score):
    """Fit a fresh clone of `model` on each training part and score the held-out part.
    Returns (per-fold AUCs, out-of-fold scores, total fit+predict seconds)."""
    oof = np.zeros(len(y))
    aucs = []
    t0 = time.time()
    for k in sorted(np.unique(fold_id)):
        train_mask, val_mask = fold_id != k, fold_id == k
        m = clone(model)                      # fresh model: nothing carries over between folds
        m.fit(X[train_mask], y[train_mask])
        oof[val_mask] = score_fn(m, X[val_mask])
        aucs.append(roc_auc_score(y[val_mask], oof[val_mask]))
    return np.array(aucs), oof, time.time() - t0


def log_run(path, run_id, model, tier, features, params, aucs, seconds, notes=''):
    """Add (or replace) one row in the experiment table."""
    row = {
        'run_id': run_id, 'model': model, 'tier': tier, 'features': features,
        'params': params, 'cv_auc_mean': float(np.mean(aucs)),
        'cv_auc_std': float(np.std(aucs, ddof=1)),
        'fold_aucs': ' '.join(f'{a:.5f}' for a in aucs),
        'fit_seconds': round(seconds, 1), 'public_lb': np.nan, 'notes': notes,
    }
    path = Path(path)
    table = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        old = old[old['run_id'] != run_id]    # re-running a cell replaces its row
        table = pd.concat([old, table], ignore_index=True)
    table.to_csv(path, index=False)
    return table


def set_public_lb(path, run_id, score):
    """Record the Kaggle score of a run after you submit it."""
    table = pd.read_csv(path)
    table.loc[table['run_id'] == run_id, 'public_lb'] = score
    table.to_csv(path, index=False)
    return table


def write_submission(ids, scores, path):
    """Write ID_code,target with scores rescaled to (0, 1] by rank.
    AUC depends only on the ranking, so this keeps the score and avoids saturation."""
    out = pd.DataFrame({'ID_code': ids, 'target': rankdata(scores) / len(scores)})
    out.to_csv(path, index=False)
    return out


def check_submission(sub, sample):
    """Return a list of format problems (empty list = looks fine)."""
    problems = []
    if list(sub.columns) != list(sample.columns):
        problems.append(f'columns differ: {list(sub.columns)} vs {list(sample.columns)}')
    if len(sub) != len(sample):
        problems.append(f'row count differs: {len(sub)} vs {len(sample)}')
    elif not (sub['ID_code'].values == sample['ID_code'].values).all():
        problems.append('ID_code values or their order differ from sample_submission')
    if sub['target'].isna().any():
        problems.append('NaN values in target')
    if not sub['target'].between(0, 1).all():
        problems.append('values outside [0, 1]')
    return problems
