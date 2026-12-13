from importlib.util import find_spec
import unittest
import numpy as np


@unittest.skipUnless(find_spec('torch'),'requires torch')
class ProjectionTests(unittest.TestCase):
    def test_strict_or_explicit_reference(self):
        import torch
        from gensort.inference.transfer import projection
        self.addCleanup(torch.set_deterministic_debug_mode,torch.get_deterministic_debug_mode())
        rng = np.random.default_rng(772)
        for n in (5,186):
            y,k = rng.normal(size=(n,4)),rng.normal(size=(23,4))
            torch.use_deterministic_algorithms(True,warn_only=True)
            with self.assertRaisesRegex(RuntimeError,'reference'):
                projection(y,k,'cpu')
            ref = projection(y,k,'reference')
            torch.use_deterministic_algorithms(True)
            for device in ('cpu','cuda'):
                if device=='cuda' and not torch.cuda.is_available():
                    with self.assertRaisesRegex(RuntimeError,'unavailable'):
                        projection(y,k,device)
                else:
                    np.testing.assert_allclose(projection(y,k,device),ref,atol=1e-11,rtol=1e-12)
