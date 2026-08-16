import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import scipy.sparse as sp
from sklearn.cross_decomposition import PLSRegression


def _get_cell_types(sc_adata, label):
    return sorted([str(s) for s in sc_adata.obs[label].unique()])


def _get_centroids(emb_sc, sc_adata, label):
    cell_types = _get_cell_types(sc_adata, label)
    centroids = []
    for ct in cell_types:
        mask = sc_adata.obs[label].astype(str) == ct
        centroids.append(emb_sc[mask.values].mean(axis=0))
    return np.array(centroids), cell_types


# ------------------------------------------------------------------
#  Cosine Softmax Deconvolution  (GSCD default)
# ------------------------------------------------------------------

def cosine_softmax_deconv(emb_sc, emb_st, sc_adata, st_adata, label,
                          temperature=0.1):
    """Non-parametric cosine-similarity-based deconvolution.

    Computes cell-type centroids from SC embeddings, then assigns
    proportions via softmax over cosine similarities scaled by 1/τ.
    """
    centroids, cell_types = _get_centroids(emb_sc, sc_adata, label)
    z_st = emb_st / (np.linalg.norm(emb_st, axis=1, keepdims=True) + 1e-12)
    z_c = centroids / (np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-12)
    sim = z_st @ z_c.T
    proportions = F.softmax(
        torch.tensor(sim / temperature, dtype=torch.float32), dim=1).numpy()
    return pd.DataFrame(proportions, index=st_adata.obs_names,
                        columns=cell_types)


# ------------------------------------------------------------------
#  Spatial Laplacian Smoothing  (post-processing)
# ------------------------------------------------------------------

def spatial_smooth(proportions_np, spatial_adj, alpha=1.0):
    """Smooth deconvolution proportions using graph Laplacian.

    Solves (I + α·L) D_smooth = D_raw  per cell-type column.
    """
    from scipy.sparse.linalg import spsolve

    adj = spatial_adj.tocsr().astype(np.float64)
    n = adj.shape[0]
    degree = np.array(adj.sum(axis=1)).flatten()
    L = sp.diags(degree) - adj
    A = sp.eye(n) + alpha * L
    A_csc = A.tocsc()

    D_smooth = np.zeros_like(proportions_np, dtype=np.float64)
    for j in range(proportions_np.shape[1]):
        D_smooth[:, j] = spsolve(A_csc, proportions_np[:, j].astype(np.float64))
    D_smooth = np.clip(D_smooth, 0, None)
    row_sums = D_smooth.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    return D_smooth / row_sums


def smooth_deconv(prop_df, spatial_adj, alpha=1.0):
    """Convenience wrapper: smooth a DataFrame of proportions."""
    smoothed = spatial_smooth(prop_df.values, spatial_adj, alpha)
    return pd.DataFrame(smoothed, index=prop_df.index,
                        columns=prop_df.columns)


# ------------------------------------------------------------------
#  PLSR Deconvolution  (CLPLS baseline, for ablation)
# ------------------------------------------------------------------

def plsr_centroid_deconv(emb_sc, emb_st, sc_adata, st_adata, label):
    """Centroid-based PLSR (original CLPLS simulated-data method)."""
    centroids, cell_types = _get_centroids(emb_sc, sc_adata, label)
    n_types = len(cell_types)
    pls = PLSRegression(n_components=n_types)
    pls.fit(centroids.T, emb_st.T)
    coef = pls.coef_
    if coef.shape[0] != centroids.shape[0]:
        coef = coef.T
    scaled = coef - np.min(coef, axis=0, keepdims=True)
    denom = np.max(coef, axis=0, keepdims=True) - np.min(
        coef, axis=0, keepdims=True)
    denom[denom == 0] = 1.0
    scaled = scaled / denom
    col_sum = scaled.sum(axis=0, keepdims=True)
    col_sum[col_sum == 0] = 1.0
    return pd.DataFrame((scaled / col_sum).T,
                        index=st_adata.obs_names, columns=cell_types)


def plsr_standard_deconv(emb_sc, emb_st, sc_adata, st_adata, label,
                         n_comp=5):
    """Standard PLSR (original CLPLS DLPFC method)."""
    pls = PLSRegression(n_components=n_comp)
    pls.fit(emb_sc.T, emb_st.T)
    coef = pls.coef_
    if coef.shape[0] != emb_sc.shape[0]:
        coef = coef.T
    map_matrix = F.softmax(torch.tensor(coef, dtype=torch.float32),
                           dim=1).numpy().T
    cell_types = _get_cell_types(sc_adata, label)
    n_type = len(cell_types)
    mat = np.zeros([sc_adata.n_obs, n_type])
    mat_df = pd.DataFrame(mat, index=sc_adata.obs_names, columns=cell_types)
    for cell in sc_adata.obs_names:
        mat_df.loc[cell, str(sc_adata.obs.loc[cell, label])] = 1
    proj = map_matrix.dot(mat_df.values)
    df = pd.DataFrame(proj, index=st_adata.obs_names, columns=cell_types)
    return df.div(df.sum(axis=1), axis=0).fillna(0)
