"""Offline input, graph, mixture and observed-fraction checks."""
from pathlib import Path
import tempfile,shutil,unittest
import numpy as np
import pandas as pd
from scipy.special import softmax
from calibrate import (graph,projection,mixture_indices,unit,fit_temperature,
                        estimate,apply,reference_features,run)
from inputs import read_counts,read_table,aligned,load_npz,write_table

BASE=Path(__file__).resolve().parents[1]
class Workflow(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.data=Path(self.temp.name)/'test'
        shutil.copytree(BASE/'example',self.data)
    def test_new_order(self):
        expected=read_counts(self.data)
        for name in ('coordinates.csv','labels.csv','spatial.csv'):
            table=read_table(self.data/name)
            if name=='spatial.csv':
                table=table[table.columns[::-1]]
            else:
                table=table.iloc[::-1]
            table.to_csv(self.data/name)
        d=read_counts(self.data)
        for field in ('x','r','y','xy','spots','genes'):
            np.testing.assert_array_equal(d[field],expected[field])
    def test_duplicate_column(self):
        f=self.data/'labels.csv'
        f.write_text('id,type,type\nc0,A,A\n',encoding='utf8')
        with self.assertRaisesRegex(ValueError,'column labels'):read_counts(self.data)
    def test_misaligned_coordinates(self):
        f=self.data/'coordinates.csv'
        f.write_text(f.read_text().replace('p001','other-spot'))
        with self.assertRaisesRegex(ValueError,'unexpected IDs'):read_counts(self.data)
    def test_same_position(self):
        f=self.data/'coordinates.csv'
        a=read_table(f)
        a.iloc[1]=a.iloc[0]
        a.to_csv(f)
        with self.assertRaisesRegex(ValueError,'distinct coordinate'):read_counts(self.data)
    def test_no_observations(self):
        # Fitted outputs must remain independent of observed.csv.
        d=read_counts(self.data)
        (self.data/'observed.csv').rename(self.data/'withheld')
        a=read_counts(self.data)
        assert d['input_digest']==a['input_digest']
        p,_,_=run(a,load_npz(BASE/'expected'/'encoder.npz'))
        r=read_table(BASE/'expected'/'joint.csv').to_numpy(float)
        np.testing.assert_allclose(p['joint'],r,atol=5.e-4,rtol=0)
    def test_no_unrelated_replay(self):
        d=read_counts(self.data)
        d['input_digest']='not-the-trained-data'
        with self.assertRaisesRegex(ValueError,'different inputs'):
            run(d,load_npz(BASE/'expected'/'encoder.npz'))
    def test_count_error(self):
        f=self.data/'spatial.csv'
        a=read_table(f)
        for v in ['-1','0.5','NaN']:
            a.iloc[0,1]=v
            a.to_csv(f)
            with self.assertRaises(ValueError):read_counts(self.data)
    def test_graph(self):
        a=graph(4,np.array([[0,1,1,2],[1,0,2,1]]))
        expected=np.array([[1,1,0,0],[1,1,1,0],[0,1,1,0],[0,0,0,1]],float)
        e=np.diag(1/np.sqrt(expected.sum(1)))
        np.testing.assert_allclose(a.toarray(),e@expected@e,atol=1.e-7)
    def test_projection(self):
        u=unit(np.array([[0.,3,2,1],[1.,2,2,3],[1.,2,2,3]]))
        p,r=projection(u)
        self.assertEqual(r,2)
        np.testing.assert_allclose(p@p,p,atol=1.e-12)
        np.testing.assert_allclose(p,p.T,atol=1.e-12)
        np.testing.assert_allclose(u@p,u,atol=1.e-12)
    def test_reference_sampling(self):
        y=read_counts(self.data)['y']
        ix,q=mixture_indices(y,11)
        self.assertEqual(ix.shape,(70000,10))
        assert np.min(np.diff(np.sort(ix,axis=1),axis=1))>0
        np.testing.assert_array_equal(q,np.stack([(y[ix[12::25]]==k).sum(1) for k in range(4)],axis=1)/10)
    def test_independent_temperature_fit(self):
        g=np.random.default_rng(3).normal(size=(16,4))
        q=softmax(2.5*g,axis=1)
        self.assertAlmostEqual(fit_temperature(g,q),2.5,places=9)
        self.assertEqual(fit_temperature(g,softmax(-g,axis=1)),0.)
    def test_equal_view(self):
        g=np.random.default_rng(19).normal(size=(90,4))
        q=softmax(g/.3,axis=1)
        z=np.zeros((len(g),5))
        w=estimate(np.c_[g,z],q)
        np.testing.assert_allclose(apply(g,z,w),q,atol=1.e-7)
if __name__=='__main__':
    unittest.main()

