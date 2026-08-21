from __future__ import annotations

import numpy as np


def informed_prior(
    theta_prior_domain: float, rho: float, min_sd: float = 0.05
) -> tuple[float, float]:
    prior_mean = rho * theta_prior_domain
    prior_sd = max(float(np.sqrt(max(1 - rho**2, 0.0))), min_sd)
    return prior_mean, prior_sd


class DomainCorrelationTable:
    def __init__(self, correlations: dict[tuple[str, str], float]):
        # Filled symmetrically so both (A,B) and (B,A) are queryable
        self.corr = {}
        for (a, b), r in correlations.items():
            self.corr[(a, b)] = r
            self.corr[(b, a)] = r

    def get_prior_for(
        self, target_domain: str, completed_domain: str, completed_theta: float
    ) -> tuple[float, float]:
        rho = self.corr.get((completed_domain, target_domain))
        if rho is None:
            # No correlation data for this domain pair: fall back to a standard normal prior
            return 0.0, 1.0
        return informed_prior(completed_theta, rho)


EXAMPLE_DOMAIN_CORRELATIONS = {
    ("leadership", "commitment"): 0.583,
    ("leadership", "behavior"): 0.688,
    ("commitment", "behavior"): 0.598,
}
