"""Frozen composition metrics used for the public benchmarks.

This is the metric implementation extracted from the authoritative formal and
confirmatory runners. JSD is the natural-log divergence, not SciPy's
square-root Jensen-Shannon distance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


EPSILON = 1e-12


def normalize_compositions(frame: pd.DataFrame, epsilon: float = EPSILON) -> np.ndarray:
    values = np.clip(frame.to_numpy(dtype=float), epsilon, None)
    return values / values.sum(axis=1, keepdims=True)


def metric_tables(
    pred: pd.DataFrame, truth: pd.DataFrame
) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
    """Compute per-spot metrics, then their arithmetic mean, plus per-type PCC."""
    common_spots = pred.index.intersection(truth.index)
    common_types = [cell_type for cell_type in pred.columns if cell_type in truth.columns]
    if not common_spots.size or not common_types:
        raise ValueError("prediction and truth have no shared spots/types")
    pred = pred.loc[common_spots, common_types]
    truth = truth.loc[common_spots, common_types]
    pp = normalize_compositions(pred)
    qq = normalize_compositions(truth)
    diff = pp - qq
    mid = 0.5 * (pp + qq)
    spot = pd.DataFrame(
        {
            "RMSE": np.sqrt(np.mean(diff**2, axis=1)),
            "MAE": np.mean(np.abs(diff), axis=1),
            "JSD": 0.5 * np.sum(pp * np.log(pp / mid), axis=1)
            + 0.5 * np.sum(qq * np.log(qq / mid), axis=1),
            "Hellinger": np.sqrt(
                0.5 * np.sum((np.sqrt(pp) - np.sqrt(qq)) ** 2, axis=1)
            ),
        },
        index=common_spots,
    )
    per_type = []
    for j, cell_type in enumerate(common_types):
        x, y = pp[:, j], qq[:, j]
        pcc = (
            float(np.corrcoef(x, y)[0, 1])
            if np.std(x) > 0 and np.std(y) > 0
            else np.nan
        )
        per_type.append(
            {
                "cell_type": cell_type,
                "RMSE": float(np.sqrt(np.mean((x - y) ** 2))),
                "MAE": float(np.mean(np.abs(x - y))),
                "PCC": pcc,
            }
        )
    per_type_frame = pd.DataFrame(per_type)
    overall = {name: float(spot[name].mean()) for name in spot.columns}
    overall["PCC_per_type_mean"] = float(per_type_frame.PCC.mean(skipna=True))
    return overall, spot, per_type_frame
