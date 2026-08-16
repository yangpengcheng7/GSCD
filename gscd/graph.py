"""Public graph-construction API.

The implementation is the audited paper implementation in :mod:`gscd.process`.
This module only exposes descriptive public names; it does not change behavior.
"""

from .process import (
    add_contrastive_label,
    corruption,
    disconnect_dif_label_nodes,
    graph_alpha,
    process_sc,
    process_st,
    sparse_mx_to_torch_edge_list,
    sparse_mx_to_torch_edge_weight,
)

__all__ = [
    "add_contrastive_label",
    "corruption",
    "disconnect_dif_label_nodes",
    "graph_alpha",
    "process_sc",
    "process_st",
    "sparse_mx_to_torch_edge_list",
    "sparse_mx_to_torch_edge_weight",
]
