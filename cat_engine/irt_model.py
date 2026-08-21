from __future__ import annotations

import numpy as np


def boundary_probabilities(
    a: float, thresholds: np.ndarray, theta_grid: np.ndarray
) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-a * (theta_grid[:, None] - thresholds[None, :])))


def category_probabilities(
    a: float, thresholds: np.ndarray, theta_grid: np.ndarray
) -> np.ndarray:
    pstar = boundary_probabilities(a, thresholds, theta_grid)
    ones = np.ones((len(theta_grid), 1))
    zeros = np.zeros((len(theta_grid), 1))
    pstar_full = np.concatenate([ones, pstar, zeros], axis=1)  # (G, K+1)
    probs = pstar_full[:, :-1] - pstar_full[:, 1:]  # (G, K)
    return np.clip(probs, 1e-6, 1.0)


def item_information(
    a: float, thresholds: np.ndarray, theta_grid: np.ndarray
) -> np.ndarray:
    pstar = boundary_probabilities(a, thresholds, theta_grid)
    ones = np.ones((len(theta_grid), 1))
    zeros = np.zeros((len(theta_grid), 1))
    pstar_full = np.concatenate([ones, pstar, zeros], axis=1)
    dprime = (
        pstar_full * (1 - pstar_full) * a
    )  # derivative of boundary function wrt theta
    numerator = (dprime[:, :-1] - dprime[:, 1:]) ** 2
    probs = category_probabilities(a, thresholds, theta_grid)
    return (numerator / probs).sum(axis=1)


class ItemBank:
    def __init__(
        self,
        item_ids: list[str],
        discrimination: np.ndarray,
        thresholds: np.ndarray,
        theta_grid: np.ndarray | None = None,
    ):
        self.item_ids = list(item_ids)
        self.a = np.asarray(discrimination)
        self.b = np.asarray(thresholds)
        self.theta_grid = (
            theta_grid if theta_grid is not None else np.linspace(-4, 4, 161)
        )

        n_items = len(self.item_ids)
        n_cat = self.b.shape[1] + 1
        self.probs = np.zeros((n_items, len(self.theta_grid), n_cat))
        self.info = np.zeros((n_items, len(self.theta_grid)))
        for i in range(n_items):
            self.probs[i] = category_probabilities(
                self.a[i], self.b[i], self.theta_grid
            )
            self.info[i] = item_information(self.a[i], self.b[i], self.theta_grid)

    def index_of(self, item_id: str) -> int:
        return self.item_ids.index(item_id)

    def n_items(self) -> int:
        return len(self.item_ids)
