"""Iterative keying rule for negatively worded items (Section V-A).

flips(m) returns the columns of a response matrix (values 1..5) to reverse-score:
  1) split the items by the sign of their loading on the first principal component;
  2) re-key, one at a time and most negative first, items whose correlation with the rest
     of the keyed domain is negative;
  3) keep the majority of items in their raw direction (an exact tie is broken by the first item).
"""
import numpy as np


def _rest_corr(X):
    tot = X.sum(axis=1, keepdims=True)
    R = tot - X
    Xc = X - X.mean(0); Rc = R - R.mean(0)
    den = np.sqrt((Xc ** 2).sum(0) * (Rc ** 2).sum(0))
    return np.where(den > 0, (Xc * Rc).sum(0) / np.where(den > 0, den, 1), 0.0)


def flips(m, it=200):
    """m: DataFrame of responses 1..5. Returns the columns to reverse-score."""
    cols = list(m.columns)
    X = m.values.astype(float)
    sd = X.std(0)
    ok = sd > 0
    C = np.corrcoef(X[:, ok], rowvar=False)
    C = np.nan_to_num(C)
    w, V = np.linalg.eigh(C)
    v = np.zeros(len(cols)); v[ok] = V[:, -1]
    f = v < 0
    Y = np.where(f, 6 - X, X)
    for _ in range(it):
        rc = _rest_corr(Y); rc[~ok] = 0
        j = int(np.argmin(rc))
        if rc[j] >= 0:
            break
        f[j] = ~f[j]; Y[:, j] = 6 - Y[:, j]
    nf = int(f.sum()); J = len(f)
    if nf > J - nf or (nf == J - nf and f[0]):
        f = ~f
    return [c for c, x in zip(cols, f) if x]
