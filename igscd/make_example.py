"""Generate the small synthetic IGSCD example. The example tests software, not accuracy."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

def generate(output):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError('Choose an empty example directory.')
    rng=np.random.default_rng(314159)
    groups=np.array(['Type_A','Type_B','Type_C','Type_D'])
    genes=[f'g{j:03}' for j in range(240)]
    rates=rng.gamma(1.3,.12,(4,len(genes)))
    for j in range(4):
        rates[j,j*45:(j+1)*45]+=rng.uniform(.6,2.7,45)
    def cells(k):
        return rng.poisson(rates[k]*rng.lognormal(0,.30,len(k))[:,None])
    label=np.repeat(np.arange(4),60)
    ref=cells(label)
    ids=[f'c{i:03}' for i in range(len(label))]
    xy=np.indices((12,12)).reshape(2,-1).T.astype(float)
    xy+=rng.uniform(-.08,.08,xy.shape)
    centres=np.array([[2,2],[2,9],[9,2],[9,9]])
    weights=np.exp(-((xy[:,None]-centres[None])**2).sum(-1)/20)+.012
    proportions=weights/weights.sum(1,keepdims=True)
    draws=np.vstack([rng.multinomial(10,p) for p in proportions])
    mix=np.vstack([cells(np.repeat(np.arange(4),row)).sum(0) for row in draws])
    spots=[f'p{i:03}' for i in range(len(xy))]
    def write(name,rows,columns,data):
        pd.DataFrame(data,index=rows,columns=columns).to_csv(
            output/name,index_label='id',float_format='%.12g',lineterminator='\n')
    write('reference.csv',ids,genes,ref)
    write('labels.csv',ids,['type'],groups[label,None])
    write('spatial.csv',spots,genes,mix)
    write('coordinates.csv',spots,['x','y'],xy)
    write('observed.csv',spots,groups,draws/10)
    print('Synthetic inputs created. observed.csv is used only by the diagnostic.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    generate(p.parse_args().output)

