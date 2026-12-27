"""IGSCD v17. Projected joint calibration with a fixed two-layer GSCD encoder.

Only reference counts, labels, spatial counts and graph information enter the fit.
The code runs on CPU with NumPy and SciPy once the encoder has been trained.
"""
import numpy as np
from scipy import sparse
from scipy.special import softmax,log_softmax
from scipy.optimize import minimize,brentq

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)

def normalized_expression(x):
    x=x.astype(np.float32)
    return np.log1p(x*(1.e4/x.sum(1,keepdims=True)))

def graph(n,edges,weight=None):
    """PyG GCNConv normalization with unit self-loops, source to target."""
    u,v=np.asarray(edges,dtype=np.int64)
    if weight is None: weight=np.ones(len(u),dtype='float32')
    keep=u!=v
    a=sparse.csr_matrix((np.asarray(weight,dtype='float32')[keep],(v[keep],u[keep])),shape=(n,n))
    a.setdiag(1.)
    d=np.asarray(a.sum(1)).ravel().astype('float32')**(-.5)
    return a.multiply(d[:,None]).multiply(d[None,:]).tocsr()

def encode(x,propagation,state):
    """Apply the archived two GCN layers, including channel-specific PReLUs."""
    h=np.asarray(x,dtype='float32')
    for suffix in ('','2'):
        w=state['conv'+suffix+'.lin.weight']
        h=h@w.T
        if propagation is not None: h=propagation@h
        h+=state['conv'+suffix+'.bias']
        h=np.where(h>=0,h,h*state['prelu'+suffix+'.weight'])
    return h

def projection(u):
    _,s,vt=np.linalg.svd(u,full_matrices=False)
    rank=int(np.sum(s>np.finfo(float).eps*max(u.shape)*s[0]))
    if rank==0: raise ValueError('No nonzero prototype.')
    p=vt[:rank].T@vt[:rank]
    np.testing.assert_allclose(u@p,u,atol=1e-9,rtol=0)
    return p,rank

def mixture_indices(y,seed):
    """2,800 ten-cell centres in 5 by 5 contexts, in the published draw order."""
    n=2800
    k=int(np.max(y))+1
    rng=np.random.default_rng(82600+seed)
    def templates():
        return np.array([rng.multinomial(10,rng.dirichlet(np.full(k,(.15,.6,2.)[i%3]))) for i in range(n)])
    q=templates()
    other=templates()
    context=np.arange(n)//3%3
    base=q.copy()
    base[context==1]=other[context==1]
    def slots(c):
        return np.repeat(np.tile(np.arange(k),len(c)),c.ravel()).reshape(len(c),10)
    def half(c):
        s=slots(c)
        return np.take_along_axis(s,np.argsort(rng.random(s.shape),axis=1)[:,:5],axis=1)
    labels=slots(base)
    mixed=context==2
    labels[mixed]=np.c_[half(q[mixed]),half(other[mixed])]
    grid=np.repeat(labels,25,axis=0)
    grid[12::25]=slots(q)
    idx=np.full(grid.shape,-1,dtype=np.int32)
    for j in range(k):
        pool=np.flatnonzero(y==j)
        if len(pool)<10: raise ValueError('Fewer than ten reference cells for a class.')
        for col in range(10):
            rows=np.where(grid[:,col]==j)[0]
            while len(rows):
                idx[rows,col]=rng.choice(pool,len(rows))
                rows=rows[np.any(idx[rows,:col]==idx[rows,col,None],axis=1)]
    if (idx<0).any() or (np.diff(np.sort(idx,axis=1),axis=1)==0).any():
        raise RuntimeError('Incomplete or duplicate cell draw within a simulated spot.')
    assert np.array_equal(y[idx],grid)
    return idx,q/10

def reference_features(d,state,u,chunk=40):
    markers=state['markers']
    idx,share=mixture_indices(d['y'],int(state['seed']))
    # Sum the libraries across the full common gene panel before marker subsetting.
    # Chunking avoids constructing a dense 70,000-by-all-genes expression matrix.
    size=d['r'].sum(1,dtype=np.int64)
    ref=d['r'][:,markers]
    a=graph(25,state['block_edges'])
    gs=[]
    zs=[]
    for first in range(0,len(share),chunk):
        last=min(first+chunk,len(share))
        ix=idx[25*first:25*last]
        sums=ref[ix].sum(1,dtype=np.int64).astype('float32')
        total=size[ix].sum(1,keepdims=True).astype('float32')
        v=np.log1p(sums*(1.e4/total))
        block=sparse.kron(sparse.eye(last-first,dtype='float32'),a,format='csr')
        g=unit(encode(v,block,state)[12::25].astype(float))@u.T
        z=unit(encode(v[12::25],None,state).astype(float))
        gs.append(g)
        zs.append(z)
    return np.vstack(gs),np.vstack(zs),share

def design(g,z,mode):
    if mode=='spatial': return g
    if mode=='central': return np.c_[np.zeros_like(g),z]
    if mode=='joint': return np.c_[g,z]
    raise ValueError(mode)

def estimate(x,q):
    k=q.shape[1]
    x=np.c_[x,np.ones(len(x))]
    prior=np.zeros((x.shape[1],k))
    prior[:k]=np.eye(k)/.3
    def objective(w):
        w=w.reshape(prior.shape)
        logs=log_softmax(x@w,axis=1)
        value=-(q*logs).sum()/len(q)+1.e-4*np.square(w-prior).sum()
        grad=x.T@(np.exp(logs)-q)/len(q)+2.e-4*(w-prior)
        return value,grad.ravel()
    sol=minimize(objective,prior.ravel(),method='L-BFGS-B',jac=True,
                 options={'ftol':1.e-10,'maxiter':1200})
    if not sol.success: raise ArithmeticError(sol.message)
    return sol.x.reshape(prior.shape)

def fit_temperature(g,q):
    def derivative(beta):
        return np.mean(((softmax(beta*g,axis=1)-q)*g).sum(1))
    if derivative(0.)>=0: return 0.
    upper=1.
    while derivative(upper)<0:
        upper*=2.
        if upper>=2**30: raise ArithmeticError('A finite optimum could not be bracketed.')
    return brentq(derivative,0.,upper)

def apply(g,z,w):
    return softmax(np.c_[g,z,np.ones(len(g))]@w,axis=1)

def run(d,state):
    if d['input_digest']!=str(state['input_digest']):
        raise ValueError('This encoder belongs to different inputs. Use fit for a new dataset.')
    if not np.array_equal(d['types'],state['types']):
        raise ValueError('Reference class order differs from the encoder.')
    markers=state['markers']
    ref_x=normalized_expression(d['r'])[:,markers]
    spot_x=normalized_expression(d['x'])[:,markers]
    h=encode(ref_x,graph(len(ref_x),state['ref_edges'],state['ref_weights']),state)
    cent=np.stack([h[d['y']==i].mean(0) for i in range(len(d['types']))])
    if np.min(np.linalg.norm(cent,axis=1))<1.e-12:
        raise ValueError('Collapsed class prototype.')
    u=unit(cent.astype(float))
    p,rank=projection(u)
    g=unit(encode(spot_x,graph(len(spot_x),state['spot_edges']),state).astype(float))@u.T
    z=unit(encode(spot_x,None,state).astype(float))
    a,b,q=reference_features(d,state,u)
    # Only the synthetic mixtures and their known fractions enter the readout fit.
    beta=fit_temperature(a,q)
    pred={'raw':softmax(g/.1,axis=1),'temperature':softmax(beta*g,axis=1)}
    coef={'U':u,'P':p,'rank':rank,'inverse_temperature':beta}
    for mode in ('joint','central','spatial'):
        x=design(a,b@p,mode)
        weight=estimate(x,q)
        v=design(g,z@p,mode)
        pred[mode]=softmax(np.c_[v,np.ones(len(g))]@weight,axis=1)
        coef['W_'+mode]=weight
    pred['mean']=(pred['central']+pred['spatial'])/2
    for v in pred.values():
        if not np.isfinite(v).all() or v.min()<0 or np.max(abs(v.sum(1)-1))>1.e-7:
            raise ArithmeticError('Invalid output probabilities.')
    return pred,{'central_response':z@u.T,'spatial_response':g},coef

