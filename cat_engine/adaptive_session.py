from __future__ import annotations

import random

import numpy as np

from .irt_model import ItemBank


class CATSession:
    def __init__(
        self,
        item_bank: ItemBank,
        prior_mean: float = 0.0,
        prior_sd: float = 1.0,
        sem_threshold: float = 0.35,
        min_items: int = 3,
        max_items: int | None = None,
        exposure_topk: int = 1,
    ):
        self.bank = item_bank
        self.theta_grid = item_bank.theta_grid
        self.max_items = max_items or item_bank.n_items()
        self.min_items = min_items
        self.sem_threshold = sem_threshold
        self.exposure_topk = max(1, exposure_topk)

        prior = np.exp(-0.5 * ((self.theta_grid - prior_mean) / prior_sd) ** 2)
        self.posterior = prior / prior.sum()
        self.theta_hat = prior_mean
        self.sem = prior_sd

        self.used_items: list[str] = []
        self.remaining = list(range(item_bank.n_items()))

    def next_item(self) -> str | None:
        """Returns the next item ID to administer, or None if no items remain."""
        if not self.remaining:
            return None
        idx = int(np.argmin(np.abs(self.theta_grid - self.theta_hat)))
        infos = [(j, self.bank.info[j, idx]) for j in self.remaining]
        infos.sort(key=lambda x: -x[1])
        top = infos[: self.exposure_topk]
        chosen = random.choice(top)[0] if self.exposure_topk > 1 else top[0][0]
        return self.bank.item_ids[chosen]

    def update(self, item_id: str, response_category: int) -> None:
        idx = self.bank.index_of(item_id)
        likelihood = self.bank.probs[idx][:, response_category]
        posterior = self.posterior * likelihood
        posterior /= posterior.sum()

        self.posterior = posterior
        self.theta_hat = float((posterior * self.theta_grid).sum())
        self.sem = float(
            np.sqrt((posterior * (self.theta_grid - self.theta_hat) ** 2).sum())
        )

        self.used_items.append(item_id)
        self.remaining.remove(idx)

    def should_stop(self) -> bool:
        n_used = len(self.used_items)
        if n_used < self.min_items:
            return False
        if n_used >= self.max_items:
            return True
        return self.sem < self.sem_threshold

    def result(self) -> dict:
        return {
            "theta_hat": self.theta_hat,
            "sem": self.sem,
            "n_items_used": len(self.used_items),
            "used_items": list(self.used_items),
        }

    def to_state(self) -> dict:
        return {
            "posterior": self.posterior.tolist(),
            "theta_hat": self.theta_hat,
            "sem": self.sem,
            "used_items": self.used_items,
            "remaining": self.remaining,
        }

    @classmethod
    def from_state(cls, item_bank: ItemBank, state: dict, **kwargs) -> CATSession:
        obj = cls(item_bank, **kwargs)
        obj.posterior = np.array(state["posterior"])
        obj.theta_hat = state["theta_hat"]
        obj.sem = state["sem"]
        obj.used_items = state["used_items"]
        obj.remaining = state["remaining"]
        return obj
