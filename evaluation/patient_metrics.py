"""Patient-level aggregation in the frozen manuscript order of operations."""

from __future__ import annotations

import pandas as pd

from .metrics import metric_tables


def add_patient_hierarchy(metadata: pd.DataFrame) -> pd.DataFrame:
    """Derive FOV, section, and patient identifiers from frozen sample IDs."""
    sample = metadata["sample_id"].astype(str)
    out = metadata.copy()
    out["fov_id"] = sample
    out["section_id"] = sample.str.replace(r"__FOV.*$", "", regex=True)
    out["patient_id"] = out["section_id"].str.replace(r" R[0-9]+$", "", regex=True)
    return out


def patient_metrics_for_seed(
    pred: pd.DataFrame, truth: pd.DataFrame, metadata: pd.DataFrame
) -> pd.DataFrame:
    """Calculate spot metrics within each patient; do not pool compositions."""
    metadata = add_patient_hierarchy(metadata)
    rows = []
    for patient in sorted(metadata.patient_id.unique()):
        spot_ids = metadata.index[metadata.patient_id == patient]
        spot_ids = spot_ids.intersection(pred.index).intersection(truth.index)
        if len(spot_ids) == 0:
            continue
        metrics, _, _ = metric_tables(pred.loc[spot_ids], truth.loc[spot_ids])
        rows.append({"patient_id": patient, "n_spots": len(spot_ids), **metrics})
    return pd.DataFrame(rows)


def average_seeds(patient_seed_metrics: pd.DataFrame) -> pd.DataFrame:
    """Average already-computed patient metrics across computational seeds."""
    metrics = ["RMSE", "JSD", "MAE", "Hellinger", "PCC_per_type_mean"]
    return patient_seed_metrics.groupby(["method", "patient_id"], as_index=False)[metrics].mean()
