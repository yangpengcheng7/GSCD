"""Validate the example predictions, label order, dimensions and pooling identity."""
import argparse
from pathlib import Path
import numpy as np
from inputs import read_table,matrix

OUTPUTS=['raw','central','spatial','mean','temperature','joint','central_response','spatial_response']

def check(folder,expected=None):
    folder=Path(folder)
    if expected is None: expected=Path(__file__).resolve().parent/'expected'
    expected=Path(expected)
    values={}
    errors={}
    for method in OUTPUTS:
        actual=read_table(folder/(method+'.csv'))
        reference=read_table(expected/(method+'.csv'))
        if not (actual.index.equals(reference.index) and actual.columns.equals(reference.columns)):
            raise ValueError('Output spot or cell-type order differs from the reference.')
        x=matrix(actual,'response')
        if x.shape!=(144,4): raise ValueError('Unexpected dimensions.')
        if method.endswith('_response'):
            if np.max(np.abs(x))>1+1e-6: raise ValueError('Invalid cosine score.')
        else:
            if x.min()<0: raise ValueError('Invalid fraction.')
            np.testing.assert_allclose(x.sum(1),1.,rtol=0,atol=1e-8)
        e=matrix(reference,'reference')
        values[method]=x
        errors[method]=float(np.max(np.abs(e-x)))
        # Minor differences are possible across numerical libraries and optimizers.
        np.testing.assert_allclose(x,e,atol=5e-4,rtol=0,err_msg=method)
    np.testing.assert_allclose((values['central']+values['spatial'])/2,values['mean'],atol=1e-9,rtol=0)
    print('PASS: all eight tables. Max absolute discrepancy %.3g.'%max(errors.values()))
    return errors

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    check(p.parse_args().folder)

