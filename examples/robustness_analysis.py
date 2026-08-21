from __future__ import annotations

import json
import sys

import numpy as np


def load_cases(path: str) -> list[dict]:
    cases = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if "r" in rec and "saving_pct" in rec and "company_id" in rec:
                cases.append(rec)
    return cases


def bootstrap_ci(
    values: np.ndarray, n_resamples: int = 5000, seed: int = 42
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    means = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        means[i] = values[idx].mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def leave_one_company_out(cases: list[dict]) -> dict:
    company_ids = sorted({c["company_id"] for c in cases})
    r_all = np.array([c["r"] for c in cases])
    saving_all = np.array([c["saving_pct"] for c in cases])

    r_means, saving_means = [], []
    for cid in company_ids:
        mask = np.array([c["company_id"] != cid for c in cases])
        r_means.append(r_all[mask].mean())
        saving_means.append(saving_all[mask].mean())

    return {
        "n_companies": len(company_ids),
        "r_range": [float(min(r_means)), float(max(r_means))],
        "saving_pct_range": [float(min(saving_means)), float(max(saving_means))],
    }


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    cases = load_cases(sys.argv[1])
    if not cases:
        print(
            "No valid records found. Check the input schema in this script's docstring."
        )
        sys.exit(1)

    r_all = np.array([c["r"] for c in cases])
    saving_all = np.array([c["saving_pct"] for c in cases])
    company_ids = {c["company_id"] for c in cases}

    print(f"Loaded {len(cases)} cases from {len(company_ids)} unique companies.")
    print(f"Overall mean r            : {r_all.mean():.4f}")
    print(f"Overall mean item saving  : {saving_all.mean():.2f}%")

    r_ci = bootstrap_ci(r_all)
    saving_ci = bootstrap_ci(saving_all)
    print("\nBootstrap 95% CI (5,000 resamples):")
    print(f"  r            : [{r_ci[0]:.4f}, {r_ci[1]:.4f}]")
    print(f"  item saving  : [{saving_ci[0]:.2f}%, {saving_ci[1]:.2f}%]")

    loo = leave_one_company_out(cases)
    print(f"\nLeave-one-company-out ({loo['n_companies']} companies):")
    print(f"  mean r range           : {loo['r_range']}")
    print(f"  mean item saving range : {loo['saving_pct_range']}")


if __name__ == "__main__":
    main()
