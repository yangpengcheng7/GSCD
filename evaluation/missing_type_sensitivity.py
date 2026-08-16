"""Frozen CosMx missing-neutrophil diagnostic."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import metric_tables


def conditional_truth(
    original_truth: pd.DataFrame, mapped_types: list[str]
) -> tuple[pd.DataFrame, pd.Series]:
    """Renormalize truth within mapped mass; zero-coverage rows remain zero."""
    mapped = original_truth.reindex(columns=mapped_types, fill_value=0.0).astype(float)
    coverage = mapped.sum(axis=1)
    conditional = mapped.div(coverage.replace(0, np.nan), axis=0).fillna(0.0)
    return conditional, coverage


def evaluate_conditional(
    pred: pd.DataFrame, original_truth: pd.DataFrame, mapped_types: list[str]
):
    truth, coverage = conditional_truth(original_truth, mapped_types)
    common = pred.index.intersection(truth.index)
    mask = coverage.loc[common] > 0
    return metric_tables(
        pred.loc[common[mask], mapped_types], truth.loc[common[mask], mapped_types]
    ), coverage


def evaluate_full_truth_with_zero_neutrophil(
    pred: pd.DataFrame,
    original_truth: pd.DataFrame,
    mapped_types: list[str],
    neutrophil_column: str = "Neutrophil",
):
    """Append pred_neutrophil=0 and evaluate all spots against full truth.

    Neutrophil PCC is undefined because the prediction column is constant zero;
    it is not converted to zero. ``metric_tables`` therefore omits that NaN from
    its mean PCC.
    """
    common = pred.index.intersection(original_truth.index)
    full_pred = pred.loc[common, mapped_types].copy()
    full_pred[neutrophil_column] = 0.0
    full_truth = original_truth.loc[common, [*mapped_types, neutrophil_column]].copy()
    return metric_tables(full_pred, full_truth)
