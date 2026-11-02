"""Demonstration on simulated data: keying, calibration, batched sessions, store and resume, comparison with
full-form scores."""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cat_engine import ItemBank, CATSession, flips
from cat_engine.calibration import calibrate_domain

rng = np.random.default_rng(2026)
J, N = 24, 600
a_true = rng.uniform(1.0, 2.8, J); b_true = np.sort(rng.normal(0, 1, (J, 4)), axis=1)
true_bank = ItemBank([f"item{j:02d}" for j in range(J)], a_true, b_true)
theta = rng.normal(size=N)
gi = np.argmin(np.abs(true_bank.theta_grid[None, :] - theta[:, None]), axis=1)
X = np.zeros((N, J), int)
for j in range(J):
    p = true_bank.probs[j][gi]; X[:, j] = (rng.random(N)[:, None] > np.cumsum(p, 1)).sum(1).clip(0, 4) + 1
reverse = [j for j in range(J) if j % 3 == 2]
X[:, reverse] = 6 - X[:, reverse]
data = pd.DataFrame(X, columns=true_bank.item_ids)

# offline: split, keying on the calibration half, calibration
perm = rng.permutation(N); cal, ev = data.iloc[perm[: N // 2]].copy(), data.iloc[perm[N // 2:]].copy()
rev = flips(cal)
for c in rev: cal[c] = 6 - cal[c]; ev[c] = 6 - ev[c]
print("reverse-keyed items found:", len(rev), "of", len(reverse))
p = calibrate_domain(cal, min_sample=100)
bank = ItemBank(p["item_ids"], np.array(p["discrimination"]), np.array(p["thresholds"]), param_set_id="demo-2026-v1")

# online: batched sessions (B = 2, k = 5); the first one is stored and resumed
full, cat, lengths = [], [], []
for n, (_, row) in enumerate(ev.iterrows()):
    ans = {i: int(row[i]) - 1 for i in bank.item_ids}
    s = CATSession(bank, exposure_topk=5, seed=n)
    while not s.should_stop():
        s.update_batch([(i, ans[i]) for i in s.next_batch(2)])
        if n == 0 and len(s.used_items) == 2:
            s = CATSession.from_state(bank, json.loads(json.dumps(s.to_state())))
    f = CATSession(bank, sem_threshold=0.0, min_items=bank.n_items())
    for i in bank.item_ids: f.update(i, ans[i])
    full.append(f.theta_hat); cat.append(s.theta_hat); lengths.append(len(s.used_items))
print(f"adaptive vs full form: r = {np.corrcoef(cat, full)[0, 1]:.3f}, mean length {np.mean(lengths):.2f} of {bank.n_items()} items")
