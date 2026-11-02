"""Offline GRM calibration (Section IV-B).

Marginal maximum likelihood with girth 0.8.0 (grm_mml with its default settings: 41 quadrature
points on [-4.5, 4.5], at most 25 iterations, discrimination bounded to [0.2, 5]). An item with
a response category unused in the calibration sample gets non-finite thresholds and is
excluded from the adaptive bank by the caller.
"""

from __future__ import annotations
import json
import numpy as np
import pandas as pd
from girth import grm_mml

from .irt_model import ItemBank


def reverse_score(matrix: pd.DataFrame, reverse_cols: set[str], max_scale: int = 5) -> pd.DataFrame:
    """(max_scale + 1) - response for the given columns."""
    out = matrix.copy()
    for c in reverse_cols:
        if c in out.columns:
            out[c] = (max_scale + 1) - out[c]
    return out


def calibrate_domain(response_matrix: pd.DataFrame, min_sample: int = 100) -> dict:
    """Fit the GRM to one domain. response_matrix: complete, keyed responses 1..K (respondents x items).
    Below min_sample respondents no calibration is done and the current parameter set is kept."""
    n_sample = response_matrix.shape[0]
    if n_sample < min_sample:
        raise ValueError(f"sample too small ({n_sample} < {min_sample}); keep the current parameter set")

    item_ids = list(response_matrix.columns)
    resp = response_matrix.values.astype(int)
    result = grm_mml(resp.T)                            # girth expects items x respondents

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
        param_set_id=params.get("param_set_id"),
    )
