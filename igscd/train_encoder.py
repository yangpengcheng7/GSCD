"""Training adapter for the unchanged shared GSCD encoder and angular loss."""
import numpy as np
import pandas as pd

def fit(d,seed=11,device='cpu'):
    import torch
    import anndata as ad
    import scanpy as sc
    from gscd import train as tr
    from gscd.process import graph_alpha
    from gscd.model import Encoder
    from gscd.arcface import ArcFaceHead
    if device=='cuda' and not torch.cuda.is_available():
        raise ValueError('A CUDA-enabled PyTorch installation and visible GPU are required.')
    tr._set_seed(seed)
    ref=ad.AnnData(d['r'].astype('float32'))
    spot=ad.AnnData(d['x'].astype('float32'))
    ref.var_names=pd.Index(d['genes'])
    spot.var_names=pd.Index(d['genes'])
    spot.obsm['spatial']=d['xy'].astype(float)
    ref.obs['ct']=pd.Categorical(d['types'][d['y']],categories=list(d['types']))
    for obj in (ref,spot):
        sc.pp.normalize_total(obj,target_sum=10000)
        sc.pp.log1p(obj)
    sc.tl.rank_genes_groups(ref,groupby='ct',method='wilcoxon',n_genes=50,use_raw=False)
    names=ref.uns['rank_genes_groups']['names']
    cols=sorted({str(name) for field in names.dtype.names for name in names[field]})
    markers=ref.var_names.get_indexer(cols)
    if markers.min()<0: raise RuntimeError('Marker lookup failed.')
    ref,spot=ref[:,cols].copy(),spot[:,cols].copy()
    tr._set_seed(seed)
    data=tr._prepare(spot,ref,'ct',device)
    def cpu(x): return x.detach().cpu().numpy()
    if not np.array_equal(cpu(data['ctype_lab']),d['y']):
        raise ValueError('Unexpected reference class order in GSCD preprocessing.')
    # Match the paired study fits, including the separate permutation stream.
    tr._set_seed(seed)
    encoder=Encoder(len(cols),128,50,data['graph_neigh']).to(device)
    head=ArcFaceHead(50,data['nclass'],s=16.,m=.3).to(device)
    criterion=torch.nn.BCEWithLogitsLoss().to(device)
    opt=torch.optim.Adam(list(encoder.parameters())+list(head.parameters()),lr=.001)
    rng=torch.Generator(device='cpu').manual_seed(707000+seed)
    history=[]
    for epoch in range(400):
        encoder.train()
        head.train()
        order=torch.randperm(len(spot),generator=rng)
        _,score,_=encoder(data['expr'],data['expr'][order],data['edge_list'],None)
        er=encoder(data['expr_sc'],None,data['edge_list_sc'],data['edge_weight_sc'])
        loss=head(er,data['ctype_lab'])+.1*criterion(score,data['label_CSL'])
        opt.zero_grad()
        loss.backward()
        opt.step()
        history.append(float(loss.detach()))
        if not np.isfinite(history[-1]): raise ArithmeticError('Nonfinite training loss.')
        if (epoch+1)%100==0: print('Epoch',epoch+1,'loss',round(history[-1],6),flush=True)
    encoder.eval()
    block=graph_alpha(np.indices((5,5)).reshape(2,-1).T.astype(float)).tocoo()
    state={name:cpu(value) for name,value in encoder.graph_encoder.state_dict().items()}
    state.update(spot_edges=cpu(data['edge_list']),ref_edges=cpu(data['edge_list_sc']),
                 ref_weights=cpu(data['edge_weight_sc']),block_edges=np.vstack((block.row,block.col)),
                 seed=seed,markers=markers,history=np.asarray(history),types=d['types'],
                 input_digest=d['input_digest'])
    # Test both graph directions against independent PyG operations before export.
    from calibrate import graph,encode
    with torch.no_grad():
        for xs,es,ws in [('expr','edge_list',None),('expr_sc','edge_list_sc','edge_weight_sc')]:
            x,e,w=data[xs],data[es],None if ws is None else data[ws]
            h=cpu(encoder.graph_encoder(x,e,w))
            q=encode(cpu(x),graph(len(x),cpu(e),None if w is None else cpu(w)),state)
            np.testing.assert_allclose(q,h,atol=3e-5,rtol=3e-5)
    return state

