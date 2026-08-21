from __future__ import annotations

import json

import numpy as np
import pandas as pd

from cat_engine import CATSession, ItemBank, calibrate_domain

SEED = 42


def auto_reverse(mat: pd.DataFrame) -> pd.DataFrame:
    m = mat.copy()
    total = m.sum(axis=1)
    for c in m.columns:
        corr = np.corrcoef(m[c], total - m[c])[0, 1]
        if corr < 0:
            m[c] = 6 - m[c]
    return m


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


def validate_one_case(
    company_id: str,
    domain: str,
    response_matrix: pd.DataFrame,
    min_n: int = 100,
    min_items: int = 8,
) -> dict:
    n = len(response_matrix)
    if n < min_n:
        return {"company_id": company_id, "domain": domain, "skip": f"N={n}<{min_n}"}

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(n)
    train = response_matrix.iloc[perm[: n // 2]]
    test = response_matrix.iloc[perm[n // 2 :]]

    train = auto_reverse(train)
    total_train_raw = response_matrix.iloc[perm[: n // 2]].sum(axis=1)
    rev_cols = [
        c
        for c in response_matrix.columns
        if np.corrcoef(
            response_matrix.iloc[perm[: n // 2]][c],
            total_train_raw - response_matrix.iloc[perm[: n // 2]][c],
        )[0, 1]
        < 0
    ]
    test = test.copy()
    for c in rev_cols:
        test[c] = 6 - test[c]

    params = calibrate_domain(train, min_sample=50)
    a = np.array(params["discrimination"], dtype=float)
    b = np.array(params["thresholds"], dtype=float)
    finite = np.isfinite(a) & np.isfinite(b).all(axis=1) & (a > 0.1) & (a < 10)
    if finite.sum() < min_items:
        return {
            "company_id": company_id,
            "domain": domain,
            "skip": f"finite_items={int(finite.sum())}<{min_items}",
        }

    kept_ids = [params["item_ids"][i] for i in range(len(a)) if finite[i]]
    bank = ItemBank(kept_ids, a[finite], b[finite])
    test = test[kept_ids]
    resp = test.values.astype(int) - 1

    full = full_item_eap(bank, resp)
    cat = np.array([run_cat(bank, resp[r]) for r in range(len(resp))])
    theta, sem, nused = cat[:, 0], cat[:, 1], cat[:, 2]
    r_val = float(np.corrcoef(theta, full)[0, 1])

    return {
        "company_id": company_id,
        "domain": domain,
        "n_items": bank.n_items(),
        "train_n": len(train),
        "test_n": len(test),
        "r": round(r_val, 4),
        "mean_items": round(float(nused.mean()), 2),
        "saving_pct": round((1 - nused.mean() / bank.n_items()) * 100, 1),
        "sem_fail_pct": round(float((sem > 0.35).mean() * 100), 1),
    }


def load_cases():

    raise NotImplementedError(
        "Point this at your own data. See the docstring for the expected "
        "interface: yield (company_id, domain, response_matrix) tuples."
    )


def main(output_path: str = "validation_results.jsonl"):
    with open(output_path, "a", encoding="utf-8") as out:
        for company_id, domain, response_matrix in load_cases():
            rec = validate_one_case(company_id, domain, response_matrix)
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            print(rec)


if __name__ == "__main__":
    main()
