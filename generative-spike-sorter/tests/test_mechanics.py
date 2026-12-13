from importlib.util import find_spec
import json
import sys
import unittest
import numpy as np
from gensort.inference.mechanics import deformation,graph
if find_spec('torch'):
    from gensort.inference.motion import spline


groups = ('a','a','a','b','b')
edges = [(0,1,1.),(1,2,2.),(3,4,4.)]
xyz = np.zeros((5,3))
xyz[:,2] = [0.,20.,40.,10.,20.]
allowed = np.zeros((5,3,2))
allowed[:3,0,0] = [1.,-2.,1.]
allowed[3:,2,1] = [1.,-1.]


def diagnostic():
    lap = graph(groups,edges)
    modes,k = deformation(xyz,groups,edges,allowed)
    energy = []
    for breaks in ([0.,.5,1.],[0.,.1,.4,.7,1.]):
        c = spline(np.linspace(0,1,201),breaks)
        q = np.linalg.lstsq(c.basis,np.linspace(0,1,201)**2,rcond=None)[0]
        energy.append([float(q @ c.mass @ q)*k[0,0],float(q @ c.velocity @ q)])
    return dict(graph_eigenvalues=np.linalg.eigvalsh(lap).tolist(),precision=k.tolist(),energy=energy)


class Mechanics(unittest.TestCase):
    def test_graph(self):
        lap = graph(groups,edges)
        np.testing.assert_array_equal(lap @ [1,1,1,0,0],np.zeros(5))
        self.assertAlmostEqual(np.linalg.eigvalsh(lap)[0],0.)
        self.assertEqual(np.linalg.matrix_rank(lap),3)
        self.assertEqual(lap[0,0],1.)
        with self.assertRaises(ValueError):
            graph(groups,edges+[(2,3,1.)])
        for bad in (np.ones(3),[-1.,0.,1.]):
            raw = allowed.copy()
            raw[:3,0,0] = bad
            with self.assertRaises(ValueError):
                deformation(xyz,groups,edges,raw)
        with self.assertRaises(ValueError):
            deformation(xyz,groups,edges[1:],allowed)

    @unittest.skipUnless(find_spec('torch'),'requires torch')
    def test_continuous_prior(self):
        report = diagnostic()
        np.testing.assert_allclose(report['precision'],np.diag([4.5,8.]))
        np.testing.assert_allclose(report['energy'],[[.9,4/3]]*2,rtol=1e-12)


if __name__=='__main__':
    print(json.dumps(diagnostic(),allow_nan=False))
    assert not {'gensort.synthetic','gensort.evaluation','gensort.legacy_v1'}.intersection(sys.modules)
