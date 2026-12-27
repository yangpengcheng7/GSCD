import unittest
import numpy as np
from itertools import permutations
from scipy.spatial.distance import jensenshannon
from scipy.integrate import dblquad
from rank_diagnostic import compare, terms


class RankTests(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(83)
        self.q, self.p0, self.p1 = r.dirichlet(np.ones(4), (3, 18))

    def test_paths(self):
        d = compare(self.q, self.p0, self.p1)
        np.testing.assert_allclose(d['order_gain'] + d['values_gain'],
                                   d['total_gain'], rtol=0, atol=1e-13)
        np.testing.assert_allclose(d['raw'], jensenshannon(self.q, self.p0, axis=1)**2,
                                   rtol=0, atol=1e-13)

    def test_same_ranking(self):
        p1 = self.p0**2
        p1 /= p1.sum(1, keepdims=True)
        np.testing.assert_allclose(compare(self.q, self.p0, p1)['order_gain'], 0, atol=1e-14)

    def test_same_shares(self):
        d = compare(self.q, self.p0, self.p0[:, ::-1])
        np.testing.assert_allclose(d['values_gain'], 0, atol=1e-14)

    def test_tie(self):
        q = [[0, 0.5, 0.4, 0.1]]
        v = [0.2, 0, 0.6, 0.2]
        x = compare(q, [[0.25]*4], [v])['raw_order_projected_values'][0]
        expected = np.mean([jensenshannon(q[0], v0)**2 for v0 in permutations(v)])
        self.assertAlmostEqual(x, expected, places=13)
        partial = compare(q, [[0.4, 0.2, 0.2, 0.2]], [v])
        expected = np.mean([jensenshannon(q[0], [0.6, *a])**2
                            for a in permutations([0.2,0.2,0])])
        self.assertAlmostEqual(partial['raw_order_projected_values'][0], expected, places=13)

    def test_scalar_swap_identity(self):
        for u, l, v, w in ((.8,.2,.75,.25), (.6,.1,.8,.02), (.11,.01,.07,.001)):
            direct = terms(u,w)+terms(l,v)-terms(u,v)-terms(l,w)
            theory = dblquad(lambda y,x: .5/(x+y), l,u,lambda _:w,lambda _:v)[0]
            self.assertGreater(direct,0)
            self.assertAlmostEqual(direct,theory,places=12)
        self.assertAlmostEqual(terms(1.,0.)+terms(0.,1.),np.log(2.),places=13)
        self.assertAlmostEqual(terms(0.,0.),0.,places=13)

    def test_ordering_minimum(self):
        for q, v in zip(self.q, self.p1):
            best = jensenshannon(np.sort(q),np.sort(v))**2
            self.assertAlmostEqual(best,min(jensenshannon(q,a)**2 for a in permutations(v)),places=12)

    def test_joint_permutation(self):
        idx = [2,0,3,1]
        a = compare(self.q,self.p0,self.p1)
        b = compare(self.q[:,idx],self.p0[:,idx],self.p1[:,idx])
        for k in a:
            np.testing.assert_allclose(a[k],b[k],rtol=0,atol=1e-14)

    def test_invalid(self):
        for q in ([], [[.2,.2]], [[.1,-.1,1]], [[np.nan,1]], [[0.,0.]], [[1]], self.q[:-1]):
            with self.assertRaises(ValueError):
                compare(q,self.p0,self.p1)


if __name__=='__main__':
    unittest.main()
