"""IGSCD v17. Label-aware count input, validation and output routines."""
from pathlib import Path
import csv, hashlib, json
import numpy as np
import pandas as pd

FILES=('reference.csv','labels.csv','spatial.csv','coordinates.csv')
def read_table(path):
    path=Path(path)
    with path.open(encoding='utf-8-sig',newline='') as source:
        header=next(csv.reader(source),[])
    if len(header)<2 or len(set(header))!=len(header) or any(not c.strip() for c in header):
        raise ValueError(f'{path.name} needs nonempty, distinct column labels, including an ID column.')
    data=pd.read_csv(path,encoding='utf-8-sig',dtype=str,keep_default_na=False)
    if data.empty or data.iloc[:,0].str.strip().eq('').any() or data.iloc[:,0].duplicated().any():
        raise ValueError(f'{path.name} needs nonempty, distinct row IDs.')
    data=data.set_index(header[0])
    data.index.name='id'
    return data

def matrix(table,kind):
    try: x=table.to_numpy(dtype='float64')
    except (TypeError,ValueError) as e: raise ValueError(f'{kind} must be numeric.') from e
    if not np.isfinite(x).all(): raise ValueError(f'Nonfinite {kind}.')
    if kind=='counts':
        if x.min()<0 or np.any(x!=np.floor(x)) or x.max()>np.iinfo('int32').max:
            raise ValueError('Use nonnegative integer counts within the int32 range.')
        if np.min(x.sum(1))==0: raise ValueError('Zero library after gene alignment.')
        x=x.astype('int32')
    return x

def aligned(table,idx,label):
    if len(idx)!=len(table) or not idx.isin(table.index).all():
        raise ValueError(f'{label} has missing or unexpected IDs.')
    return table.loc[idx]

def data_digest(folder):
    h=hashlib.sha256()
    for name in FILES:
        h.update(name.encode())
        h.update(hashlib.sha256((Path(folder)/name).read_bytes().replace(b'\r\n',b'\n')).digest())
    return h.hexdigest()

def read_counts(folder):
    folder=Path(folder)
    ref,lab,st,xy=[read_table(folder/f) for f in FILES]
    if list(lab)!=['type'] or list(xy)!=['x','y']:
        raise ValueError('Expected type in labels.csv and x,y in coordinates.csv.')
    label=aligned(lab,ref.index,'Labels')['type']
    if label.str.strip().eq('').any() or 'id' in set(label): raise ValueError('Blank or reserved label.')
    coords=matrix(aligned(xy,st.index,'Coordinates'),'coordinates')
    if len(st)<11 or len(np.unique(coords,axis=0))!=len(st):
        raise ValueError('Provide at least 11 spots and distinct coordinate pairs.')
    names=ref.columns[ref.columns.isin(st.columns)]
    if len(names)<50: raise ValueError('At least 50 matched gene IDs required for marker selection.')
    groups=np.asarray(pd.unique(label),dtype=str)
    y=pd.Index(groups).get_indexer(label)
    if len(groups)<2 or np.min(np.bincount(y))<10:
        raise ValueError('At least two types and 10 reference cells per type are required.')
    r=matrix(ref.loc[:,names],'counts')
    x=matrix(st.loc[:,names],'counts')
    return dict(r=r,x=x,genes=names.to_numpy(dtype=str),xy=coords,y=y,types=groups,
                spots=st.index.to_numpy(dtype=str),input_digest=data_digest(folder))

def load_npz(path):
    with np.load(path,allow_pickle=False) as z:
        return dict(z)
def write_json(path,entry):
    Path(path).write_text(json.dumps(entry,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')

def write_table(path,x,rows,cols):
    pd.DataFrame(x,index=rows,columns=cols).to_csv(path,index_label='id',
            float_format='%.12g',lineterminator='\n')

def diagnose(raw,joint,observed,out):
    from rank_diagnostic import compare
    p0,p1,q=map(read_table,(raw,joint,observed))
    def align_both(z,title):
        t=aligned(z,p0.index,title)
        if set(t.columns)!=set(p0.columns):
            raise ValueError(f'{title} uses a different set of cell types.')
        return t.loc[:,p0.columns]
    p1=align_both(p1,'Joint estimate')
    q=align_both(q,'Measured fractions')
    terms=compare(*(matrix(z,'fractions') for z in (q,p0,p1)))
    summary={k:float(v.mean()) for k,v in terms.items()}
    out.mkdir(exist_ok=False,parents=True)
    write_table(out/'loss_by_spot.csv',np.column_stack(list(terms.values())),p0.index,list(terms))
    write_json(out/'summary.json',summary)
    print(json.dumps(summary,indent=2))
    return summary

