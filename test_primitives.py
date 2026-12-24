import unittest
import torch
from core.neurogenesis import SwiGLU
from core.plasticity import should_grow
from imprint.woodbury_solver import solve_delta

class Tests(unittest.TestCase):
    def test_widen(self):
        torch.manual_seed(42)
        m = SwiGLU(8, 12).double()
        x = torch.randn(4, 8, dtype=torch.double)
        torch.testing.assert_close(m(x), m.widened(5)(x), atol=1e-12, rtol=1e-12)
    def test_solver(self):
        for d,n in [(4,8),(8,4)]:
            K = torch.randn(d,n,dtype=torch.double)
            R = torch.randn(3,n,dtype=torch.double)
            B = torch.randn(d,2,dtype=torch.double)
            P = torch.randn(d,2,dtype=torch.double)
            D = solve_delta(K,R,B,P)
            grad = (D@K-R)@K.T + D@B@B.T + D@P@P.T + .02*D
            torch.testing.assert_close(grad,torch.zeros_like(grad),atol=1e-9,rtol=0)
    def test_growth(self):
        self.assertTrue(should_grow(.9,.01))
        self.assertFalse(should_grow(.5,.01))

if __name__ == '__main__': unittest.main()
