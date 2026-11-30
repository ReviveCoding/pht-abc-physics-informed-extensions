import unittest
import numpy as np
from fractions import Fraction as Q
from pht_abc_pinn_v4.pht import GuardedClock,LogBlendClock
from pht_abc_pinn_v4.pde import exact_single_ball_certificate,certified_candidate
from pht_abc_pinn_v4.operational import _largest_certificate
from pht_abc_pinn_v3.operational import DecisionSnapshot

class V4Contracts(unittest.TestCase):
    def test_guard_uses_neural_inside_and_parametric_far_outside(self):
        p=lambda x:np.exp(np.asarray(x));n=lambda x:np.exp(2*np.asarray(x))
        g=GuardedClock(p,n,-.5,.5,.1)
        self.assertAlmostEqual(g(np.array([0.]))[0],1.)
        self.assertAlmostEqual(g(np.array([2.]))[0],np.exp(2),places=10)
    def test_log_blend_endpoints(self):
        p=lambda x:np.exp(np.asarray(x));n=lambda x:np.exp(2*np.asarray(x))
        np.testing.assert_allclose(LogBlendClock(p,n,0)([.4]),p([.4]))
        np.testing.assert_allclose(LogBlendClock(p,n,1)([.4]),n([.4]))
    def test_exact_ball_certificate_accepts_center_when_initial_outside(self):
        initial=[20.,0,0,0];center=[0.,0,0,0];endpoint=center
        c=exact_single_ball_certificate(initial,endpoint,center,Q(1,4))
        self.assertTrue(c["accepted"]);self.assertTrue(c["strict"])
    def test_exact_ball_certificate_rejects_bad_direction(self):
        c=exact_single_ball_certificate([2.,0,0,0],[3.,0,0,0],[0.,0,0,0],Q(1,4))
        self.assertFalse(c["accepted"])
    def test_certified_candidate_noop_on_rejection(self):
        e,r=certified_candidate(np.array([0.,0,0,0]),np.array([1.,0,0,0]),[[0.,0,0,0]],[Q(1,100)])
        np.testing.assert_array_equal(e,0);self.assertFalse(r["committed"])
    def test_largest_expiry_is_latest_valid_candidate(self):
        s=DecisionSnapshot("p","h","plan",20,.5)
        mass=lambda d: Q(0) if d<10 else Q(1,2)
        c=_largest_certificate(s,Q(3,4),mass,[1,5,10,19])
        self.assertEqual(c.deadline,Q(5))

if __name__=="__main__":unittest.main()
