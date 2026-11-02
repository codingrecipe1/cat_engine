"""Graded response model (Samejima, 1969).

Category probabilities and Fisher information are precomputed on a theta grid
(default: 161 points on [-4, 4]), so scoring and item selection are table look-ups.
"""

from __future__ import annotations
import numpy as np


def boundary_probabilities(a: float, thresholds: np.ndarray, theta_grid: np.ndarray) -> np.ndarray:
    """P*_c(theta) for c = 1..K-1 (Eq. (1)); shape (G, K-1)."""
    return 1.0 / (1.0 + np.exp(-a * (theta_grid[:, None] - thresholds[None, :])))


def category_probabilities(a: float, thresholds: np.ndarray, theta_grid: np.ndarray) -> np.ndarray:
    """P(X = c | theta) for c = 0..K-1 with P*_0 = 1 and P*_K = 0; shape (G, K), clipped at 1e-6."""
    pstar = boundary_probabilities(a, thresholds, theta_grid)
    ones = np.ones((len(theta_grid), 1))
    zeros = np.zeros((len(theta_grid), 1))
    pstar_full = np.concatenate([ones, pstar, zeros], axis=1)  # (G, K+1)
    probs = pstar_full[:, :-1] - pstar_full[:, 1:]              # (G, K)
    return np.clip(probs, 1e-6, 1.0)


def item_information(a: float, thresholds: np.ndarray, theta_grid: np.ndarray) -> np.ndarray:
    """Item information on the grid (Eq. (4)); shape (G,)."""
    pstar = boundary_probabilities(a, thresholds, theta_grid)
    ones = np.ones((len(theta_grid), 1))
    zeros = np.zeros((len(theta_grid), 1))
    pstar_full = np.concatenate([ones, pstar, zeros], axis=1)
    dprime = pstar_full * (1 - pstar_full) * a
    numerator = (dprime[:, :-1] - dprime[:, 1:]) ** 2
    probs = category_probabilities(a, thresholds, theta_grid)
    return (numerator / probs).sum(axis=1)


class ItemBank:
    """Calibrated items of one domain with precomputed probabilities and information."""

    def __init__(self, item_ids: list[str], discrimination: np.ndarray, thresholds: np.ndarray,
                 theta_grid: np.ndarray | None = None, param_set_id: str | None = None):
        """thresholds: (n_items, K-1), ordered within each item. param_set_id: version of the parameter set."""
        self.item_ids = list(item_ids)
        self.a = np.asarray(discrimination)
        self.b = np.asarray(thresholds)
        self.theta_grid = theta_grid if theta_grid is not None else np.linspace(-4, 4, 161)
        self.param_set_id = param_set_id

        n_items = len(self.item_ids)
        n_cat = self.b.shape[1] + 1
        self.probs = np.zeros((n_items, len(self.theta_grid), n_cat))
        self.info = np.zeros((n_items, len(self.theta_grid)))
        for i in range(n_items):
            self.probs[i] = category_probabilities(self.a[i], self.b[i], self.theta_grid)
            self.info[i] = item_information(self.a[i], self.b[i], self.theta_grid)

    def index_of(self, item_id: str) -> int:
        return self.item_ids.index(item_id)

    def n_items(self) -> int:
        return len(self.item_ids)
