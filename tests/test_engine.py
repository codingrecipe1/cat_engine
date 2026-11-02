"""Tests on synthetic item banks. Run: python3 -m pytest tests  (or python3 tests/test_engine.py)"""
import os, sys, json
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "validation"))
os.environ.setdefault("CAT_WORKDIR", os.path.join(ROOT, "tests", "_work"))

from cat_engine import ItemBank, CATSession, informed_prior, flips


def make_bank(J=20, seed=0, pid="test-v1"):
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.8, 3.0, J)
    b = np.sort(rng.normal(0, 1, (J, 4)), axis=1)
    return ItemBank([f"i{j}" for j in range(J)], a, b, param_set_id=pid)


def simulate_responses(bank, N, seed=1):
    rng = np.random.default_rng(seed)
    th = rng.normal(size=N); g = bank.theta_grid
    gi = np.argmin(np.abs(g[None, :] - th[:, None]), axis=1)
    R = np.zeros((N, bank.n_items()), int)
    for j in range(bank.n_items()):
        p = bank.probs[j][gi]                         # N x K
        u = rng.random(N)[:, None]
        R[:, j] = (u > np.cumsum(p, 1)).sum(1).clip(0, p.shape[1] - 1)
    return R


def run_session(bank, resp, **kw):
    s = CATSession(bank, **kw)
    while not s.should_stop():
        batch = s.next_batch(1)
        if not batch: break
        s.update_batch([(i, int(resp[bank.index_of(i)])) for i in batch])
    return s


def test_vectorized_simulation_matches_session_at_k1():
    """common.simulate reproduces CATSession exactly at k = 1."""
    import common as C
    bank = make_bank(); R = simulate_responses(bank, 300)
    S = C.simulate(bank, R, k=1, m=3, sem=0.35, B=1)
    for n in range(len(R)):
        s = run_session(bank, R[n], sem_threshold=0.35, min_items=3, exposure_topk=1, seed=0)
        assert len(s.used_items) == S["n"][n]
        assert [bank.index_of(i) for i in s.used_items] == list(S["order"][n][: S["n"][n]])
        assert abs(s.theta_hat - S["theta"][n]) < 1e-9 and abs(s.sem - S["psd"][n]) < 1e-9


def test_vectorized_simulation_matches_session_for_k_gt_1_and_batches():
    """With the same uniform draws, common.simulate and CATSession agree for k = 3, 5, 10 and B = 1, 2, 3."""
    import common as C
    bank = make_bank(J=24, seed=4); R = simulate_responses(bank, 60, seed=9)

    class SharedDraws(CATSession):
        def __init__(self, *a, u=None, **kw):
            super().__init__(*a, **kw); self._u = u
        def _draw(self, n):
            self.n_draws += 1
            return int(self._u.random(1)[0] * n)

    for k in (3, 5, 10):
        for B in (1, 2, 3):
            for n in range(len(R)):
                S = C.simulate(bank, R[n:n + 1], k=k, B=B, rng=np.random.default_rng(1000 + n))
                s = SharedDraws(bank, exposure_topk=k, seed=0, u=np.random.default_rng(1000 + n))
                while not s.should_stop():
                    batch = s.next_batch(B)
                    if not batch: break
                    s.update_batch([(i, int(R[n, bank.index_of(i)])) for i in batch])
                assert len(s.used_items) == S["n"][0], (k, B, n)
                assert [bank.index_of(i) for i in s.used_items] == list(S["order"][0][: S["n"][0]]), (k, B, n)
                assert abs(s.theta_hat - S["theta"][0]) < 1e-9 and abs(s.sem - S["psd"][0]) < 1e-9


def test_batch_items_distinct_and_randomized_when_k_le_B():
    bank = make_bank()
    first = set()
    for seed in range(30):
        s = CATSession(bank, exposure_topk=3, seed=seed)
        batch = s.next_batch(3)
        assert len(batch) == 3 and len(set(batch)) == 3
        first.add(tuple(sorted(batch)))
    assert len(first) > 1, "with k <= B the batch composition must still vary"


def test_seeded_replay_and_resume_are_exact():
    bank = make_bank(); R = simulate_responses(bank, 1, seed=5)[0]
    answers = {bank.item_ids[j]: int(R[j]) for j in range(bank.n_items())}
    a = CATSession.replay(bank, seed=123, answers=answers, batch_size=2, exposure_topk=5)
    b = CATSession.replay(bank, seed=123, answers=answers, batch_size=2, exposure_topk=5)
    assert a.used_items == b.used_items and a.theta_hat == b.theta_hat
    # store after the first batch, resume, and finish
    s = CATSession(bank, seed=123, exposure_topk=5)
    s.update_batch([(i, answers[i]) for i in s.next_batch(2)])
    state = json.loads(json.dumps(s.to_state()))
    t = CATSession.from_state(bank, state)
    while not t.should_stop():
        t.update_batch([(i, answers[i]) for i in t.next_batch(2)])
    assert t.used_items == a.used_items and t.theta_hat == a.theta_hat


def test_resume_refuses_other_parameter_set():
    bank = make_bank(pid="v1"); s = CATSession(bank, seed=1)
    other = make_bank(pid="v2")
    try:
        CATSession.from_state(other, s.to_state()); assert False
    except ValueError:
        pass


def test_cross_domain_prior_variance():
    m, sd = informed_prior(1.0, 0.6, psd_u=0.4)
    assert abs(m - 0.6) < 1e-12 and abs(sd ** 2 - (1 - 0.36 * (1 - 0.16))) < 1e-12
    _, sd0 = informed_prior(1.0, 0.6, psd_u=0.0)
    assert sd > sd0


def test_iterative_keying_with_half_reversed_items():
    rng = np.random.default_rng(3); N, J = 400, 20
    th = rng.normal(size=N); rev = np.arange(J) % 2 == 1; rev[0] = False
    X = np.clip(np.round(3 + 1.2 * th[:, None] * np.where(rev, -1, 1) + rng.normal(0, 0.8, (N, J))), 1, 5).astype(int)
    m = pd.DataFrame(X, columns=[f"c{j}" for j in range(J)])
    assert set(flips(m)) == {f"c{j}" for j in range(J) if rev[j]}


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
