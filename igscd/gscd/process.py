"""Data preprocessing: graph construction for ST and SC data.

Directly adapted from the original CLPLS process.py and util.py,
kept in a single file for self-containedness.
"""
import numpy as np
import torch
import scipy.sparse as sp
import networkx as nx
import gudhi
from sklearn.neighbors import kneighbors_graph


def graph_alpha(spatial_locs, n_neighbors=10):
    """Build alpha-complex spatial proximity graph."""
    A_knn = kneighbors_graph(spatial_locs, n_neighbors=n_neighbors,
                              mode='distance')
    estimated_graph_cut = A_knn.sum() / float(A_knn.count_nonzero())
    spatial_locs_list = spatial_locs.tolist()
    n_node = len(spatial_locs_list)
    alpha_complex = gudhi.AlphaComplex(points=spatial_locs_list)
    simplex_tree = alpha_complex.create_simplex_tree(
        max_alpha_square=estimated_graph_cut ** 2)
    skeleton = simplex_tree.get_skeleton(1)
    G = nx.Graph()
    G.add_nodes_from(range(n_node))
    for s in skeleton:
        if len(s[0]) == 2:
            G.add_edge(s[0][0], s[0][1])
    for i in range(n_node):
        try:
            G.remove_edge(i, i)
        except nx.NetworkXError:
            pass
    return nx.to_scipy_sparse_array(G, format='coo')


def add_contrastive_label(adata):
    n_spot = adata.n_obs
    label_CSL = np.concatenate([np.ones([n_spot, 1]),
                                np.zeros([n_spot, 1])], axis=1)
    adata.obsm['label_CSL'] = label_CSL


def disconnect_dif_label_nodes(ctype_lab, fadj):
    fadj = fadj.tocoo().astype(np.float32)
    drop = []
    for i in range(len(fadj.col)):
        if ctype_lab[fadj.col[i]] != ctype_lab[fadj.row[i]]:
            drop.append(i)
    fadj.row = np.delete(fadj.row, drop)
    fadj.col = np.delete(fadj.col, drop)
    fadj.data = np.delete(fadj.data, drop)
    return fadj


def sparse_mx_to_torch_edge_list(sparse_mx):
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    return torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))


def sparse_mx_to_torch_edge_weight(sparse_mx):
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    return torch.from_numpy(sparse_mx.data)


def corruption(x, edge_index):
    return x[torch.randperm(x.size(0))], edge_index


# ------------------------------------------------------------------
#  High-level helpers
# ------------------------------------------------------------------

def process_st(st_adata):
    spatial_locs = st_adata.obsm['spatial']
    sadj = graph_alpha(spatial_locs, n_neighbors=10)
    n = sadj.shape[0]
    neigh_sp = sadj.copy().tocsr().astype(np.float32)
    neigh_sp = neigh_sp + sp.eye(n, format='csr', dtype=np.float32)
    neigh_coo = neigh_sp.tocoo()
    indices = torch.from_numpy(
        np.vstack((neigh_coo.row, neigh_coo.col)).astype(np.int64))
    values = torch.from_numpy(neigh_coo.data)
    graph_neigh = torch.sparse_coo_tensor(indices, values,
                                          torch.Size([n, n])).coalesce()
    if 'label_CSL' not in st_adata.obsm:
        add_contrastive_label(st_adata)
    label_CSL = torch.FloatTensor(st_adata.obsm['label_CSL'])
    return sadj, graph_neigh, label_CSL


def process_sc(sc_adata, key):
    import scanpy as _sc
    ctype = sc_adata.obs[key]
    temp = [*ctype.unique()]
    ctype_dict_r = {v: k for k, v in enumerate(temp)}
    ctype_lab = torch.LongTensor(
        np.array([ctype_dict_r[ii] for ii in ctype]))
    if 'connectivities' not in sc_adata.obsp:
        _sc.pp.neighbors(sc_adata, use_rep='X' if sc_adata.obsm.get('X_pca') is None else 'X_pca')
    fadj = sc_adata.obsp['connectivities']
    fadj = disconnect_dif_label_nodes(ctype_lab, fadj)
    return ctype_lab, fadj
