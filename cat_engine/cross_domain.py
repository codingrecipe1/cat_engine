"""Sequential cross-domain prior (Section III-B-6, Eq. (5)); optional, disabled by default.

After domain u is completed with estimate theta_u and posterior SD s_u, the prior for the next
domain is N(rho * theta_u, 1 - rho^2 (1 - s_u^2)).
"""

from __future__ import annotations
import numpy as np


def informed_prior(theta_u: float, rho: float, psd_u: float = 0.0, min_sd: float = 0.05) -> tuple[float, float]:
    """(mean, SD) of the prior for the next domain."""
    prior_mean = rho * theta_u
    var = 1.0 - rho ** 2 * (1.0 - psd_u ** 2)
    prior_sd = max(float(np.sqrt(max(var, 0.0))), min_sd)
    return prior_mean, prior_sd


def disattenuated_rho(theta_u: np.ndarray, psd_u: np.ndarray, theta_v: np.ndarray, psd_v: np.ndarray,
                      clip: float = 0.95) -> float:
    """Correlation of full-form EAP scores, disattenuated by the EAP reliabilities."""
    r = np.corrcoef(theta_u, theta_v)[0, 1]
    rel_u = theta_u.var() / (theta_u.var() + (psd_u ** 2).mean())
    rel_v = theta_v.var() / (theta_v.var() + (psd_v ** 2).mean())
    return float(np.clip(r / np.sqrt(rel_u * rel_v), -clip, clip))


class DomainCorrelationTable:
    """Latent correlations between domain pairs, stored with the parameter set."""

    def __init__(self, correlations: dict[tuple[str, str], float]):
        self.corr = {}
        for (a, b), r in correlations.items():
            self.corr[(a, b)] = r
            self.corr[(b, a)] = r

    def get_prior_for(self, target_domain: str, completed_domain: str,
                      completed_theta: float, completed_psd: float) -> tuple[float, float]:
        rho = self.corr.get((completed_domain, target_domain))
        if rho is None:
            return 0.0, 1.0
        return informed_prior(completed_theta, rho, completed_psd)
