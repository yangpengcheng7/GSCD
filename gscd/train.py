"""Training functions for GSCD and CLPLS baseline."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from .model import Encoder, MLP
from .arcface import ArcFaceHead
from .process import (process_st, process_sc, corruption,
                      sparse_mx_to_torch_edge_list,
                      sparse_mx_to_torch_edge_weight)


def _to_tensor(X, device):
    if type(X).__module__ != np.__name__:
        X = X.todense()
    return torch.tensor(np.array(X), dtype=torch.float32, device=device)


def _prepare(st_adata, sc_adata, label_key, device):
    sadj, graph_neigh, label_CSL = process_st(st_adata)
    ctype_lab, snn = process_sc(sc_adata, label_key)

    expr = _to_tensor(st_adata.X, device)
    edge_list = sparse_mx_to_torch_edge_list(sadj).to(device)

    expr_sc = _to_tensor(sc_adata.X, device)
    edge_list_sc = sparse_mx_to_torch_edge_list(snn).to(device)
    edge_weight_sc = sparse_mx_to_torch_edge_weight(snn).to(device)

    return {
        'expr': expr, 'edge_list': edge_list,
        'expr_sc': expr_sc, 'edge_list_sc': edge_list_sc,
        'edge_weight_sc': edge_weight_sc,
        'ctype_lab': ctype_lab.to(device),
        'label_CSL': label_CSL.to(device),
        'graph_neigh': graph_neigh.to(device),
        'nclass': int(ctype_lab.max().item()) + 1,
        'sadj': sadj,
    }


# ------------------------------------------------------------------
#  GSCD training  (ArcFace replaces NLL)
# ------------------------------------------------------------------

def train_gscd(st_adata, sc_adata, label_key, device,
               hidden=128, dim_out=50, epochs=400, lr=1e-3,
               lambda_dgi=0.1, arc_s=16.0, arc_m=0.3,
               seed=None, verbose=True):
    """Train GSCD: GCN+DGI encoder with ArcFace classification.

    Returns (emb_st, emb_sc, sadj) as numpy arrays.
    """
    if seed is not None:
        _set_seed(seed)

    d = _prepare(st_adata, sc_adata, label_key, device)

    model = Encoder(st_adata.n_vars, hidden, dim_out,
                    d['graph_neigh']).to(device)
    arc_head = ArcFaceHead(dim_out, d['nclass'],
                           s=arc_s, m=arc_m).to(device)
    loss_CSL = nn.BCEWithLogitsLoss().to(device)

    opt = torch.optim.Adam(
        list(model.parameters()) + list(arc_head.parameters()), lr=lr)

    desc = f'GSCD(s={arc_s},m={arc_m})' if verbose else None
    iterator = tqdm(range(epochs), desc=desc) if verbose else range(epochs)

    for _ in iterator:
        model.train(); arc_head.train()
        expr_a, _ = corruption(d['expr'], d['edge_list'])
        z_t, ret, _ = model(d['expr'], expr_a, d['edge_list'], None)
        z_c = model(d['expr_sc'], None, d['edge_list_sc'],
                    d['edge_weight_sc'])

        l_arc = arc_head(z_c, d['ctype_lab'])
        l_dgi = loss_CSL(ret, d['label_CSL'])
        loss = l_arc + lambda_dgi * l_dgi

        opt.zero_grad()
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        expr_a, _ = corruption(d['expr'], d['edge_list'])
        z_t, _, _ = model(d['expr'], expr_a, d['edge_list'], None)
        z_c = model(d['expr_sc'], None, d['edge_list_sc'],
                    d['edge_weight_sc'])
    return z_t.cpu().numpy(), z_c.cpu().numpy(), d['sadj']


# ------------------------------------------------------------------
#  CLPLS baseline  (NLL, for ablation comparison)
# ------------------------------------------------------------------

def train_clpls_baseline(st_adata, sc_adata, label_key, device,
                         hidden=128, dim_out=50, epochs=400,
                         lr_enc=1e-3, lr_mlp=5e-4,
                         lambda_dgi=0.1, seed=None, verbose=True):
    """Original CLPLS training with NLL classification loss."""
    if seed is not None:
        _set_seed(seed)

    d = _prepare(st_adata, sc_adata, label_key, device)

    model = Encoder(st_adata.n_vars, hidden, dim_out,
                    d['graph_neigh']).to(device)
    mlp = MLP(nfeat=dim_out, nhid=25, nclass=d['nclass']).to(device)
    loss_CSL = nn.BCEWithLogitsLoss().to(device)

    opt = torch.optim.Adam(model.parameters(), lr=lr_enc)
    mlp_opt = torch.optim.Adam(mlp.parameters(), lr=lr_mlp,
                                weight_decay=5e-4)

    desc = 'CLPLS(NLL)' if verbose else None
    iterator = tqdm(range(epochs), desc=desc) if verbose else range(epochs)

    for _ in iterator:
        model.train(); mlp.train()
        expr_a, _ = corruption(d['expr'], d['edge_list'])
        z_t, ret, _ = model(d['expr'], expr_a, d['edge_list'], None)
        z_c = model(d['expr_sc'], None, d['edge_list_sc'],
                    d['edge_weight_sc'])

        loss = (F.nll_loss(mlp(z_c), d['ctype_lab'])
                + lambda_dgi * loss_CSL(ret, d['label_CSL']))

        opt.zero_grad(); mlp_opt.zero_grad()
        loss.backward()
        opt.step(); mlp_opt.step()

    model.eval()
    with torch.no_grad():
        expr_a, _ = corruption(d['expr'], d['edge_list'])
        z_t, _, _ = model(d['expr'], expr_a, d['edge_list'], None)
        z_c = model(d['expr_sc'], None, d['edge_list_sc'],
                    d['edge_weight_sc'])
    return z_t.cpu().numpy(), z_c.cpu().numpy(), d['sadj']


# ------------------------------------------------------------------

def _set_seed(s):
    import random
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
