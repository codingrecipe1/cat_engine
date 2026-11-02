"""Adaptive session for one respondent in one domain (Algorithm 1).

EAP scoring on the grid, posterior-SD stopping, and randomesque selection: the next item is drawn
uniformly from the k most informative remaining items at the current estimate. The B items of a
batch are drawn one after another at the same estimate, each from the top-k of the items not yet
chosen. The draws are a counter-based function of the seed, so a stored session (to_state) needs
only the seed and the number of draws, and can be resumed or replayed exactly.
"""

from __future__ import annotations
import numpy as np

from .irt_model import ItemBank

_MASK = (1 << 64) - 1


def _mix(seed: int, counter: int) -> int:
    """splitmix64 of (seed, counter)."""
    z = (seed * 0x9E3779B97F4A7C15 + counter * 0xBF58476D1CE4E5B9 + 0x632BE59BD9B4E019) & _MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK
    return z ^ (z >> 31)


class CATSession:
    def __init__(
        self,
        item_bank: ItemBank,
        prior_mean: float = 0.0,
        prior_sd: float = 1.0,
        sem_threshold: float = 0.35,
        min_items: int = 3,
        max_items: int | None = None,
        exposure_topk: int = 5,
        seed: int | None = None,
        param_set_id: str | None = None,
    ):
        """Defaults follow the paper: tau = 0.35, m = 3, k = 5 (k = 1 is maximum information).
        The prior is N(0, 1) unless the cross-domain prior is used. A seed is drawn if none is given."""
        self.bank = item_bank
        self.theta_grid = item_bank.theta_grid
        self.max_items = max_items or item_bank.n_items()
        self.min_items = min_items
        self.sem_threshold = sem_threshold
        self.exposure_topk = max(1, exposure_topk)
        self.prior_mean, self.prior_sd = float(prior_mean), float(prior_sd)
        self.param_set_id = param_set_id if param_set_id is not None else item_bank.param_set_id
        self.seed = int(seed) if seed is not None else int(np.random.SeedSequence().entropy % (2 ** 32))
        self.n_draws = 0

        prior = np.exp(-0.5 * ((self.theta_grid - self.prior_mean) / self.prior_sd) ** 2)
        self.posterior = prior / prior.sum()
        self.theta_hat = self.prior_mean
        self.sem = self.prior_sd

        self.used_items: list[str] = []
        self.responses: list[int] = []
        self.remaining = list(range(item_bank.n_items()))

    def _select(self, exclude: set[int]) -> int | None:
        cand = [j for j in self.remaining if j not in exclude] if exclude else self.remaining
        if not cand:
            return None
        g = int(np.argmin(np.abs(self.theta_grid - self.theta_hat)))
        infos = sorted(((j, self.bank.info[j, g]) for j in cand), key=lambda x: -x[1])   # ties keep bank order
        top = infos[: self.exposure_topk]
        if self.exposure_topk == 1:
            return top[0][0]
        return top[self._draw(len(top))][0]

    def _draw(self, n: int) -> int:
        """Uniform index in 0..n-1."""
        self.n_draws += 1
        return _mix(self.seed, self.n_draws) % n

    def next_item(self) -> str | None:
        """Next item, or None if the bank is exhausted."""
        j = self._select(set())
        return None if j is None else self.bank.item_ids[j]

    def next_batch(self, batch_size: int = 1) -> list[str]:
        """Up to batch_size items chosen at the current estimate (NEXT_BATCH in Algorithm 1)."""
        room = self.max_items - len(self.used_items)
        chosen: list[int] = []
        for _ in range(max(0, min(batch_size, room))):
            j = self._select(set(chosen))
            if j is None:
                break
            chosen.append(j)
        return [self.bank.item_ids[j] for j in chosen]

    def update(self, item_id: str, response_category: int) -> None:
        """Record one answer; response_category is the keyed category 0..K-1."""
        idx = self.bank.index_of(item_id)
        likelihood = self.bank.probs[idx][:, response_category]
        posterior = self.posterior * likelihood
        posterior /= posterior.sum()

        self.posterior = posterior
        self.theta_hat = float((posterior * self.theta_grid).sum())
        self.sem = float(np.sqrt((posterior * (self.theta_grid - self.theta_hat) ** 2).sum()))

        self.used_items.append(item_id)
        self.responses.append(int(response_category))
        self.remaining.remove(idx)

    def update_batch(self, answers: list[tuple[str, int]]) -> None:
        for item_id, cat in answers:
            self.update(item_id, cat)

    def should_stop(self) -> bool:
        """SHOULD_STOP in Algorithm 1."""
        n_used = len(self.used_items)
        if n_used >= self.max_items or not self.remaining:
            return True
        if n_used < self.min_items:
            return False
        return self.sem < self.sem_threshold

    def result(self) -> dict:
        return {
            "theta_hat": self.theta_hat,
            "sem": self.sem,
            "n_items_used": len(self.used_items),
            "used_items": list(self.used_items),
            "param_set_id": self.param_set_id,
        }

    def to_state(self) -> dict:
        return {
            "param_set_id": self.param_set_id,
            "settings": {"prior_mean": self.prior_mean, "prior_sd": self.prior_sd,
                         "sem_threshold": self.sem_threshold, "min_items": self.min_items,
                         "max_items": self.max_items, "exposure_topk": self.exposure_topk},
            "seed": self.seed,
            "n_draws": self.n_draws,
            "posterior": self.posterior.tolist(),
            "theta_hat": self.theta_hat,
            "sem": self.sem,
            "used_items": list(self.used_items),
            "responses": list(self.responses),
            "remaining": list(self.remaining),
        }

    @classmethod
    def from_state(cls, item_bank: ItemBank, state: dict) -> "CATSession":
        """Resume a stored session; only with the parameter set it was started with."""
        if state.get("param_set_id") is not None and item_bank.param_set_id is not None \
                and state["param_set_id"] != item_bank.param_set_id:
            raise ValueError("session was started with a different parameter set; load that version to resume")
        obj = cls(item_bank, seed=state["seed"], param_set_id=state.get("param_set_id"), **state["settings"])
        obj.n_draws = int(state["n_draws"])
        obj.posterior = np.array(state["posterior"])
        obj.theta_hat = state["theta_hat"]
        obj.sem = state["sem"]
        obj.used_items = list(state["used_items"])
        obj.responses = list(state["responses"])
        obj.remaining = list(state["remaining"])
        return obj

    @classmethod
    def replay(cls, item_bank: ItemBank, seed: int, answers: dict[str, int], batch_size: int = 1, **settings) -> "CATSession":
        """Re-run a session from its seed and answers {item_id: keyed category}."""
        s = cls(item_bank, seed=seed, **settings)
        while not s.should_stop():
            batch = s.next_batch(batch_size)
            if not batch:
                break
            s.update_batch([(i, answers[i]) for i in batch])
        return s
