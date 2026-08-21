from __future__ import annotations

import json

import numpy as np
import pandas as pd
from girth import grm_mml

from .irt_model import ItemBank


def reverse_score(
    matrix: pd.DataFrame, reverse_cols: set[str], max_scale: int = 5
) -> pd.DataFrame:
    out = matrix.copy()
    for c in reverse_cols:
        if c in out.columns:
            out[c] = (max_scale + 1) - out[c]
    return out


def calibrate_domain(response_matrix: pd.DataFrame, min_sample: int = 100) -> dict:
    n_sample = response_matrix.shape[0]
    if n_sample < min_sample:
        raise ValueError(
            f"Insufficient sample size ({n_sample} < minimum {min_sample}). "
            f"This domain should be excluded from this calibration cycle and kept on the fixed-form instrument."
        )

    item_ids = list(response_matrix.columns)
    resp = response_matrix.values.astype(int)  # (n_resp, n_items), values 1..K
    result = grm_mml(resp.T)  # girth expects shape (n_items, n_resp)

    return {
        "item_ids": item_ids,
        "discrimination": result["Discrimination"].tolist(),
        "thresholds": result["Difficulty"].tolist(),
        "n_sample": n_sample,
        "n_items": len(item_ids),
        "aic": result.get("AIC"),
        "bic": result.get("BIC"),
    }


def save_params(params: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(params, f, ensure_ascii=False, indent=2)


def load_item_bank(path: str, theta_grid: np.ndarray | None = None) -> ItemBank:
    with open(path, "r", encoding="utf-8") as f:
        params = json.load(f)
    return ItemBank(
        item_ids=params["item_ids"],
        discrimination=np.array(params["discrimination"]),
        thresholds=np.array(params["thresholds"]),
        theta_grid=theta_grid,
    )
