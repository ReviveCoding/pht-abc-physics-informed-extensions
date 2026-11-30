"""Mathematical regression tests for PDE certificates and frozen-score UQ."""
import math
import unittest

import numpy as np
from scipy.integrate import quad

from pht_abc_pinn import pde, uq


class PDETests(unittest.TestCase):
    def test_spectral_norm_is_continuous_integral(self):
        c=np.array([0.2,-0.1,0.04,0.01])
        value=quad(lambda x:float(np.sum(c*np.sin(np.pi*np.arange(1,5)*x))**2),0,1,
                   epsabs=1e-12)[0]
        self.assertAlmostEqual(value,float(pde.continuous_l2_squared(c)),places=12)

    def test_exact_adjoint_change_without_reference_input(self):
        rng=np.random.default_rng(101)
        mu=rng.uniform(0,10,100);forcing=rng.normal(size=(100,4))
        c=rng.normal(scale=.02,size=(100,4));delta=rng.normal(scale=.01,size=(100,4))
        truth=pde.exact_coefficients(mu,forcing)
        exact=pde.continuous_l2_squared(c+delta-truth)-pde.continuous_l2_squared(c-truth)
        cert=pde.directional_change_certificate(c,delta,mu,forcing)
        np.testing.assert_allclose(cert,exact,atol=1e-13,rtol=1e-12)

    def test_frozen_envelope_and_monotone_steps(self):
        rng=np.random.default_rng(102)
        mu=rng.uniform(0,12,40);f=rng.normal(size=(40,4));c=rng.normal(scale=.03,size=(40,4))
        output,hist,lo,hi=pde.constrained_corrections(c,mu,f,steps=9)
        self.assertTrue(np.all(output>=lo-1e-13));self.assertTrue(np.all(output<=hi+1e-13))
        np.testing.assert_allclose(lo,c-.12/pde.BASE)
        truth=pde.exact_coefficients(mu,f)
        for event in hist:
            change=pde.continuous_l2_squared(event["before"]+event["delta"]-truth)-pde.continuous_l2_squared(event["before"]-truth)
            self.assertTrue(np.all(change<=1e-13))

    def test_adjoint_gain_can_beat_raw_residual_ranking(self):
        c=np.array([[.01,0,0,.002]]);mu=np.zeros(1);f=np.zeros_like(c)
        adj,_,_,_=pde.constrained_corrections(c,mu,f,steps=1,policy="adjoint")
        raw,_,_,_=pde.constrained_corrections(c,mu,f,steps=1,policy="residual")
        self.assertLess(pde.continuous_l2_squared(adj)[0],pde.continuous_l2_squared(raw)[0])

    def test_nonlinear_remainder_prevents_false_acceptance(self):
        r=pde.nonlinear_newton_regression()
        self.assertTrue(r["naive_false_accept"]);self.assertTrue(r["corrected_rejects"])
        self.assertAlmostEqual(r["actual_change"],r["remainder_corrected_change"],places=11)
        self.assertAlmostEqual(r["new_squared_error"],16.4025,places=10)

    def test_signed_tube_repairs_complete_abstention(self):
        r=pde.signed_tube_regression()
        self.assertLess(r["quadrature_identity_error"],1e-10)
        useful=[row for row in r["rows"] if 0<row["alpha"]<2]
        self.assertTrue(all(not row["norm_only_accept"] for row in useful))
        self.assertTrue(all(row["signed_accept"] for row in useful))
        self.assertTrue(all(abs(row["signed_tube_bound"]-row["actual_change"])<1e-12 for row in useful))


class UQTests(unittest.TestCase):
    def test_rank_infinity_and_positive_scale(self):
        self.assertEqual(uq.conformal_rank(39,.1),36)
        self.assertTrue(math.isinf(uq.upper_quantile([.2,.3],.1)))
        with self.assertRaises(ValueError): uq.FrozenScore(np.ones(2),np.array([1.,0.]))

    def test_snapshot_arrays_are_read_only(self):
        score=uq.FrozenScore(np.array([3.]),np.array([1.]))
        with self.assertRaises(ValueError): score.lower_prediction[0]=4

    def test_version_and_origin_changes_rejected(self):
        score=uq.FrozenScore(np.array([3.]),np.array([1.]))
        oracle=uq.PassiveRevealOracle([2.5],[1.],[1],score)
        with self.assertRaises(ValueError): oracle.observe(0,.1,1,predictor_version="new")
        with self.assertRaises(ValueError): oracle.observe(0,.1,1,score_version="new")
        with self.assertRaises(ValueError): oracle.observe(0,.1,1,origin=1)
        with self.assertRaises(ValueError): oracle.observe(0,.1,1,cohort_id="new")
        self.assertEqual(oracle.state.cost,0)

    def test_oracle_charges_only_actual_followup_and_blocks_overspend(self):
        score=uq.FrozenScore(np.array([3.]),np.array([1.]))
        oracle=uq.PassiveRevealOracle([1.2],[1.],[1],score)
        spent=oracle.observe(0,.5,.5)
        self.assertAlmostEqual(spent,.2)
        self.assertTrue(oracle.state.failed[0])
        with self.assertRaises(ValueError): oracle.observe(0,.1,.5)
        fresh=uq.PassiveRevealOracle([3.],[0.],[1],score)
        with self.assertRaises(ValueError): fresh.observe(0,1,.5)

    def test_observed_state_has_no_hidden_lifetime_field(self):
        score=uq.FrozenScore(np.array([3.]),np.array([1.]))
        state=uq.PassiveRevealOracle([2.5],[1.],[1],score).state
        self.assertFalse(hasattr(state,"lifetimes"));self.assertFalse(hasattr(state,"_lifetimes"))

    def test_pathwise_score_dominance_and_coverage_event(self):
        rng=np.random.default_rng(7)
        for trial in range(30):
            n=39;x=rng.choice([-1,1],n);L=3+.2*x;scores=rng.beta(2,5,n)
            score=uq.FrozenScore(L,np.ones(n));life=L-scores
            oracle=uq.PassiveRevealOracle(life,L-rng.uniform(.7,1.15,n),x,score)
            oldq=uq.upper_quantile(oracle.state.upper_scores,.1)
            out=uq.run_acquisition(oracle,6.,"adaptive_survival",trial)
            self.assertTrue(np.all(oracle.state.upper_scores>=scores-1e-12))
            self.assertGreaterEqual(out["final_q"]+1e-12,uq.upper_quantile(scores,.1))
            self.assertLessEqual(out["final_q"],oldq+1e-12)
            self.assertLessEqual(out["cost"],6.+1e-10)
            self.assertTrue(out["monotone_scores"])

    def test_duration_policy_lexicographic_selection(self):
        value=uq.duration_toy()
        self.assertEqual(value["selected_cap"],.2)
        lookup={r["cap"]:r for r in value["rows"]}
        self.assertAlmostEqual(lookup[.15]["success_probability"],.75)
        self.assertAlmostEqual(lookup[.2]["success_probability"],1.)
        self.assertAlmostEqual(lookup["until_failure"]["success_probability"],.5)
        self.assertAlmostEqual(lookup[.2]["expected_cost"],1.175,places=10)
        self.assertTrue(all(r["max_cost"]<=1.25+1e-12 for r in value["rows"]))

    def test_wilson_interval_contains_observed_proportion(self):
        lo,hi=uq.wilson_interval(90,100)
        self.assertLess(lo,.9);self.assertGreater(hi,.9)


if __name__=="__main__":
    unittest.main()
