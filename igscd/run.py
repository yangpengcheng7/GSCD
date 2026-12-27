"""IGSCD v17: fit a new dataset, replay a frozen fit or evaluate aligned fractions."""
import argparse
import os
from pathlib import Path
import time
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from threadpoolctl import threadpool_limits
from inputs import read_counts,write_json,write_table,diagnose,load_npz
from calibrate import run

HERE=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(required=True,dest='mode')
    for name in ('fit','replay','demo'):
        cmd=subs.add_parser(name)
        if name!='demo':
            cmd.add_argument('input',type=Path,help='Folder with the four input CSVs')
        if name=='fit':
            cmd.add_argument('--device',choices=['cpu','cuda'],default='cpu')
            cmd.add_argument('--seed',type=int,default=11)
        if name=='replay':
            cmd.add_argument('--encoder',type=Path,required=True)
        cmd.add_argument('--out',type=Path,required=True)
    cmd=subs.add_parser('diagnose',help='Score two predictions in the presence of observations')
    for key in ['raw','joint','observed','out']:
        cmd.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args()
    if not __debug__: raise RuntimeError('Run with assertions enabled.')
    if args.out.exists(): raise FileExistsError('Use a new output folder.')
    if args.mode=='diagnose':
        diagnose(args.raw,args.joint,args.observed,args.out)
        return
    if args.mode=='demo':
        args.input=HERE/'example'
        args.encoder=HERE/'expected'/'encoder.npz'
    start=time.monotonic()
    d=read_counts(args.input)
    with threadpool_limits(limits=1):
        if args.mode=='fit':
            from train_encoder import fit
            state=fit(d,args.seed,args.device)
        else:
            state=load_npz(args.encoder)
        pred,resp,coef=run(d,state)
    args.out.mkdir(exist_ok=False,parents=True)
    if args.mode=='fit':
        np.savez_compressed(args.out/'encoder.npz',**state)
    np.savez_compressed(args.out/'coefficients.npz',**coef,types=d['types'],markers=d['genes'][state['markers']])
    for k,v in {**pred,**resp}.items():
        write_table(args.out/(k+'.csv'),v,d['spots'],d['types'])
    report={'version':'17.0','mode':args.mode,'seed':int(state['seed']),
            'cells':len(d['r']),'spots':len(d['x']),'types':list(d['types']),
            'genes':len(d['genes']),'markers':len(state['markers']),'rank':int(coef['rank']),
            'inverse_temperature':float(coef['inverse_temperature']),
            'input_sha256':d['input_digest'],'seconds':round(time.monotonic()-start,3)}
    write_json(args.out/'run.json',report)
    print('Wrote joint, raw, temperature, central, spatial and mean fractions plus the two score matrices.')
    print('Locations:',len(d['x']),'Types:',len(d['types']),'Elapsed seconds:',report['seconds'])
    if args.mode=='demo':
        from check_example import check
        check(args.out)

if __name__=='__main__':
    main()

