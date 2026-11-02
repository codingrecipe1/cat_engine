"""Polychoric correlations, parallel analysis, Schmid-Leiman indices, and RMSD item fit."""

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.stats import norm

XG, WG = leggauss(48)


def thresholds(X, K=5):
    """Normal cut points (J, K+1) for X in 0..K-1."""
    N, J = X.shape
    t = np.full((J, K + 1), np.inf)
    t[:, 0] = -np.inf
    for c in range(1, K):
        p = np.clip((X < c).mean(0), 1e-4, 1 - 1e-4)
        t[:, c] = norm.ppf(p)
    return t


def bvn_cdf(h, k, rho):
    """Bivariate normal CDF (Gauss-Legendre integration over rho)."""
    hf = np.where(np.isfinite(h), h, 0.0)
    kf = np.where(np.isfinite(k), k, 0.0)
    base = norm.cdf(h) * norm.cdf(k)
    r = rho[..., None] * (XG + 1) / 2  # (..., nodes)
    w = rho[..., None] * WG / 2
    hh, kk = hf[..., None], kf[..., None]
    dens = np.exp(-(hh**2 - 2 * r * hh * kk + kk**2) / (2 * (1 - r**2))) / (
        2 * np.pi * np.sqrt(1 - r**2)
    )
    integ = (dens * w).sum(-1)
    fin = np.isfinite(h) & np.isfinite(k)
    return np.where(fin, base + integ, base)


def polychoric(X, K=5):
    N, J = X.shape
    t = thresholds(X, K)
    I, L = np.triu_indices(J, 1)
    P = len(I)
    cnt = np.zeros((P, K, K))
    for a in range(K):
        for b in range(K):
            cnt[:, a, b] = ((X[:, I] == a) & (X[:, L] == b)).sum(0)
    H = t[I][:, :, None] * np.ones((1, 1, K + 1))
    KK = t[L][:, None, :] * np.ones((1, K + 1, 1))

    def ll(rho):
        F = bvn_cdf(H, KK, np.broadcast_to(rho[:, None, None], H.shape))
        F = np.where(np.isneginf(H) | np.isneginf(KK), 0.0, F)
        F = np.where(np.isposinf(H) & np.isposinf(KK), 1.0, F)
        F = np.where(np.isposinf(H) & np.isfinite(KK), norm.cdf(KK), F)
        F = np.where(np.isposinf(KK) & np.isfinite(H), norm.cdf(H), F)
        pi = F[:, 1:, 1:] - F[:, :-1, 1:] - F[:, 1:, :-1] + F[:, :-1, :-1]
        return (cnt * np.log(np.clip(pi, 1e-12, 1))).sum((1, 2))

    lo, hi = np.full(P, -0.98), np.full(P, 0.98)
    g = (np.sqrt(5) - 1) / 2
    x1 = hi - g * (hi - lo)
    x2 = lo + g * (hi - lo)
    f1, f2 = ll(x1), ll(x2)
    for _ in range(36):
        m = f1 < f2
        lo = np.where(m, x1, lo)
        hi = np.where(m, hi, x2)
        x1n = hi - g * (hi - lo)
        x2n = lo + g * (hi - lo)
        x1, x2 = x1n, x2n
        f1, f2 = ll(x1), ll(x2)
    rho = (lo + hi) / 2
    R = np.eye(J)
    R[I, L] = rho
    R[L, I] = rho
    w, V = np.linalg.eigh(R)
    if w.min() < 1e-6:
        w = np.clip(w, 1e-6, None)
        R = V @ np.diag(w) @ V.T
        d = np.sqrt(np.diag(R))
        R = R / d[:, None] / d[None, :]
    return R


def parallel_analysis(X, reps=20, rng=None):
    rng = rng or np.random.default_rng(0)
    R = polychoric(X)
    ev = np.sort(np.linalg.eigvalsh(R))[::-1]
    rand = []
    for _ in range(reps):
        Xp = np.column_stack([rng.permutation(X[:, j]) for j in range(X.shape[1])])
        rand.append(np.sort(np.linalg.eigvalsh(polychoric(Xp)))[::-1])
    thr = np.percentile(np.array(rand), 95, axis=0)
    nf = 0
    while nf < len(ev) and ev[nf] > thr[nf]:
        nf += 1
    return R, ev, thr, nf


def one_factor_resid(R):
    from factor_analyzer import FactorAnalyzer

    fa = FactorAnalyzer(
        n_factors=1, rotation=None, method="minres", is_corr_matrix=True
    )
    fa.fit(R)
    lam = fa.loadings_[:, 0]
    Res = R - np.outer(lam, lam)
    iu = np.triu_indices(len(R), 1)
    return (
        lam,
        float(np.sqrt((Res[iu] ** 2).mean())),
        float((np.abs(Res[iu]) > 0.10).mean()),
    )


def schmid_leiman(R, nf):
    from factor_analyzer import FactorAnalyzer

    fa = FactorAnalyzer(
        n_factors=nf, rotation="oblimin", method="minres", is_corr_matrix=True
    )
    fa.fit(R)
    Lam = fa.loadings_
    Phi = fa.phi_ if fa.phi_ is not None else np.eye(nf)
    if nf == 2:
        gam = np.full(2, np.sqrt(max(Phi[0, 1], 1e-6)))
    else:
        f2 = FactorAnalyzer(
            n_factors=1, rotation=None, method="minres", is_corr_matrix=True
        )
        f2.fit(Phi)
        gam = f2.loadings_[:, 0]
    gam = np.clip(gam, -0.999, 0.999)
    lg = Lam @ gam
    ls = Lam * np.sqrt(1 - gam**2)[None, :]
    ecv = float((lg**2).sum() / ((lg**2).sum() + (ls**2).sum()))
    tot = R.sum()
    omega_h = float(lg.sum() ** 2 / tot)
    omega_t = float((lg.sum() ** 2 + (ls.sum(0) ** 2).sum()) / tot)
    return ecv, omega_h, omega_t


def rmsd_fit(bank, R):
    """RMSD per item (largest over categories), from posterior-weighted pseudo-counts on the grid."""
    import common as C

    N, J = R.shape
    lp = np.broadcast_to(C.logprior(bank), (N, len(bank.theta_grid))).copy()
    LP = np.log(bank.probs)
    for j in range(J):
        lp += LP[j][:, R[:, j]].T
    w = C.post_stats(lp, bank.theta_grid)[2]
    Ng = w.sum(0)
    f = Ng / N
    out = []
    for j in range(J):
        O = np.stack(
            [(w * (R[:, j] == k)[:, None]).sum(0) for k in range(bank.probs.shape[2])],
            1,
        )  # G x K
        Pobs = O / np.maximum(Ng[:, None], 1e-12)
        out.append(
            float(np.sqrt((f[:, None] * (Pobs - bank.probs[j]) ** 2).sum(0)).max())
        )
    return np.array(out)
