from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
import pandas as pd

from cat_engine import CATSession, ItemBank, calibrate_domain


def simulate_grm_responses(
    n_respondents: int, n_items: int, rng: np.random.Generator, n_categories: int = 5
) -> tuple[pd.DataFrame, np.ndarray]:
    true_theta = rng.normal(0, 1, size=n_respondents)
    true_a = rng.uniform(0.8, 2.2, size=n_items)
    # K-1 sorted, increasing category thresholds per item, roughly spanning [-2, 2]
    true_b = np.sort(rng.normal(0, 1.1, size=(n_items, n_categories - 1)), axis=1)

    responses = np.zeros((n_respondents, n_items), dtype=int)
    for j in range(n_items):
        pstar = 1.0 / (
            1.0 + np.exp(-true_a[j] * (true_theta[:, None] - true_b[j][None, :]))
        )
        ones = np.ones((n_respondents, 1))
        zeros = np.zeros((n_respondents, 1))
        pfull = np.concatenate([ones, pstar, zeros], axis=1)
        probs = np.clip(pfull[:, :-1] - pfull[:, 1:], 1e-6, 1.0)
        probs = probs / probs.sum(axis=1, keepdims=True)
        cum = np.cumsum(probs, axis=1)
        u = rng.uniform(size=n_respondents)
        cat_idx = (u[:, None] > cum).sum(axis=1)  # 0-indexed category
        responses[:, j] = (
            cat_idx + 1
        )  # store as 1..K, matching the paper's raw Likert coding

    cols = [f"item_{j + 1:02d}" for j in range(n_items)]
    return pd.DataFrame(responses, columns=cols), true_theta


def full_item_eap(bank: ItemBank, resp_0indexed: np.ndarray) -> np.ndarray:
    grid = bank.theta_grid
    prior = np.exp(-0.5 * grid**2)
    out = np.zeros(len(resp_0indexed))
    for r in range(len(resp_0indexed)):
        post = prior.copy()
        for j in range(bank.n_items()):
            post = post * bank.probs[j][:, resp_0indexed[r, j]]
        post = post / post.sum()
        out[r] = (post * grid).sum()
    return out


def run_cat(
    bank: ItemBank,
    resp_row: np.ndarray,
    sem_threshold: float = 0.35,
    min_items: int = 3,
):
    session = CATSession(bank, sem_threshold=sem_threshold, min_items=min_items)
    while not session.should_stop():
        item_id = session.next_item()
        if item_id is None:
            break
        session.update(item_id, resp_row[bank.index_of(item_id)])
    res = session.result()
    return res["theta_hat"], res["sem"], res["n_items_used"]


def main():
    rng = np.random.default_rng(42)
    n_items = 20
    n_respondents = 400

    df, _true_theta = simulate_grm_responses(n_respondents, n_items, rng)

    # Split-sample design: half for calibration, half for evaluation (Section V-A)
    perm = rng.permutation(n_respondents)
    calib = df.iloc[perm[: n_respondents // 2]]
    evalset = df.iloc[perm[n_respondents // 2 :]]

    print(
        f"Simulated {n_respondents} respondents x {n_items} items "
        f"(5-point Likert). Calibration n={len(calib)}, Evaluation n={len(evalset)}."
    )

    params = calibrate_domain(calib, min_sample=50)
    a_all = np.array(params["discrimination"], dtype=float)
    b_all = np.array(params["thresholds"], dtype=float)

    finite = (
        np.isfinite(a_all)
        & np.isfinite(b_all).all(axis=1)
        & (a_all > 0.1)
        & (a_all < 10)
    )
    kept_ids = [params["item_ids"][i] for i in range(len(a_all)) if finite[i]]
    if len(kept_ids) < 8:
        raise RuntimeError(
            f"Only {len(kept_ids)} items survived calibration filtering; "
            f"re-run with a different seed or a larger sample."
        )
    evalset = evalset[kept_ids]

    bank = ItemBank(
        item_ids=kept_ids,
        discrimination=a_all[finite],
        thresholds=b_all[finite],
    )
    print(
        f"Calibrated {len(a_all)} items, {bank.n_items()} kept after quality filtering "
        f"(mean discrimination = {a_all[finite].mean():.3f})."
    )

    resp = evalset.values.astype(int) - 1  # 0-indexed categories
    full_theta = full_item_eap(bank, resp)

    cat_results = np.array([run_cat(bank, resp[r]) for r in range(len(resp))])
    theta_cat, sem_cat, n_used = cat_results[:, 0], cat_results[:, 1], cat_results[:, 2]

    r_val = np.corrcoef(theta_cat, full_theta)[0, 1]
    saving_pct = (1 - n_used.mean() / bank.n_items()) * 100
    sem_fail_pct = (sem_cat > 0.35).mean() * 100

    print("\n=== CAT vs. full-item evaluation ===")
    print(f"Full-scale correlation r        : {r_val:.3f}")
    print(
        f"Mean items used                 : {n_used.mean():.2f} / {bank.n_items()} "
        f"({saving_pct:.1f}% item reduction)"
    )
    print(f"SEM-threshold shortfall rate     : {sem_fail_pct:.1f}%")
    print(
        "\n(These numbers will vary run to run relative to the paper's real-data results, "
        "since this demo uses simulated responses. Its purpose is to demonstrate the "
        "calibration -> adaptive-session -> evaluation pipeline end to end, not to "
        "reproduce the paper's reported figures.)"
    )


if __name__ == "__main__":
    main()
