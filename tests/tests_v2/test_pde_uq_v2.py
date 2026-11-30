"""Contract and counterexample tests for PDE/UQ follow-up."""
import unittest
from fractions import Fraction as Q

import numpy as np

from pht_abc_pinn_v2 import pde, uq
from pht_abc_pinn.uq import FrozenScore, ObservationState


class PDECertificates(unittest.TestCase):
    def test_rational_sqrt_is_outward(self):
        for q in [Q(0),Q(2),Q(1,7),Q(2**-30),Q(10**30+3,10**30)]:
            upper=pde.sqrt_upper(q)
            self.assertGreaterEqual(upper*upper,q)
            if upper:
                self.assertLess((upper-Q(1,10**16))**2,q)

    def test_nonlinear_residual_ball_and_signed_change(self):
        rng=np.random.default_rng(21219)
        for _ in range(20):
            truth=rng.normal(0,.8,4);reference=truth+rng.normal(0,.05,4)
            current=truth+rng.normal(0,.4,4);delta=rng.normal(0,.4,4)
            beta,mu,kappa=.3,1.2,4.
            forcing=pde.exact_operator(pde.qpolynomial(truth),beta,mu,kappa)
            eps,_=pde.residual_error_radius(reference,forcing,beta,mu,kappa)
            self.assertLessEqual(pde.actual_squared_error(reference,truth),eps*eps)
            dq=[Q(float(x)) for x in delta]
            bound,_=pde.certify_correction(current,dq,reference,eps)
            current_poly=pde.qpolynomial(current)
            updated=pde.qadd(current_poly,pde.qpolynomial(dq))
            truthpoly=pde.qpolynomial(truth)
            enew=pde.qadd(updated,pde.qscale(truthpoly,Q(-1)))
            eold=pde.qadd(current_poly,pde.qscale(truthpoly,Q(-1)))
            change=pde.qinner(enew,enew)-pde.qinner(eold,eold)
            self.assertLessEqual(change,bound)

    def test_zero_ball_cannot_certify_direction(self):
        self.assertGreater(pde.centered_zero_ball_bound([1.,0,0,0],Q(3)),0)

    def test_projection_and_reused_ball_preserve_monotonicity(self):
        truth=np.array([1.,-.5,.2,.1]);initial=np.array([2.,-.2,.5,.5])
        forcing=pde.exact_operator(pde.qpolynomial(truth),.4,1.,2.)
        coarse=pde.one_newton(initial,.4,1.,2.,pde._moments(forcing))
        eps,_=pde.residual_error_radius(coarse,forcing,.4,1.,2.)
        corrected,history,lo,hi=pde.signed_corrections(initial,coarse,eps,radius=.18)
        self.assertTrue(np.all(corrected>=lo)&np.all(corrected<=hi))
        self.assertLessEqual(pde.actual_squared_error(corrected,truth),pde.actual_squared_error(initial,truth))
        for h in history:
            if h.get("committed"):
                self.assertLess(Q(int(h["bound_numerator"]),int(h["bound_denominator"])),0)
                self.assertLessEqual(pde.actual_squared_error(h["proposed_coeff"],truth),pde.actual_squared_error(h["current_coeff"],truth))

    def test_invalid_stability_assumptions_rejected(self):
        for params in [(-.1,1,1),(.1,0,1),(.1,1,-1)]:
            with self.assertRaises(ValueError):
                pde.residual_error_radius([0]*4,[Q(1)],*params)
        with self.assertRaises(ValueError):
            pde.certify_correction([0]*4,[1]*4,[0]*4,Q(-1))
        with self.assertRaises(ValueError):
            pde.qpolynomial([1,2,3])

    def test_direct_solution_is_not_a_new_adjoint_mechanism(self):
        rng=np.random.default_rng(181)
        coeff=rng.normal(0,.1,(32,4));mu=rng.uniform(0,10,32);forcing=rng.normal(0,1,(32,4))
        actual=pde.legacy.constrained_corrections(coeff,mu,forcing,policy="adjoint")[0]
        control=pde.scaled_residual_corrections(coeff,mu,forcing)
        np.testing.assert_array_equal(actual,control)


class UQContracts(unittest.TestCase):
    def make_state(self,upper,failed=None):
        upper=np.asarray(upper,float);n=len(upper)
        return ObservationState(FrozenScore(np.full(n,3.),np.ones(n)),np.ones(n),3-upper,
            np.zeros(n,dtype=bool) if failed is None else np.asarray(failed,bool))

    def test_order_statistic_and_irreversible_failures(self):
        self.assertEqual(uq.conformal_rank(39,.1),36)
        state=self.make_state([.2]*35+[.9]*4,[False]*35+[True]*4)
        self.assertEqual(uq.feasibility(state,10)["reason"],"irreversible_failures")
        self.assertEqual(uq.feasibility(self.make_state([.2]*36+[.9]*3),0)["reason"],"target_reached")

    def test_budget_and_query_lower_bounds(self):
        state=self.make_state([.2]*34+[1.]*5)
        gate=uq.feasibility(state,.4,setup=.02)
        self.assertEqual(gate["reason"],"cost_lower_bound")
        self.assertAlmostEqual(gate["lower_cost"],.44)
        self.assertEqual(uq.feasibility(state,.5,setup=.02)["reason"],"potentially_feasible")
        state.queries=127
        self.assertEqual(uq.feasibility(state,10)["reason"],"query_cap_lower_bound")

    def test_budget_uses_max_action_cost_not_expected_cost(self):
        score=FrozenScore(np.array([3.]),np.ones(1))
        oracle=uq.PassiveTaskOracle([1.1],[1.],[1],score,setup=.02)
        with self.assertRaises(ValueError):oracle.observe(0,.5,budget=.5)
        spent=oracle.observe(0,.5,budget=.52)
        self.assertAlmostEqual(spent,.12)
        self.assertTrue(oracle.state.failed[0])
        with self.assertRaises(ValueError):oracle.observe(0,.01,budget=1.)

    def test_future_plan_and_rul_target(self):
        score=FrozenScore(np.array([3.]),np.ones(1))
        oracle=uq.PassiveTaskOracle([2.],[1.],[1],score)
        with self.assertRaises(ValueError):oracle.observe(0,.1,1.,plan_id="new_load")
        self.assertAlmostEqual(uq.rul_horizon_quantile_target(3.,2.,1.4),.8)
        with self.assertRaises(ValueError):uq.rul_horizon_quantile_target(3.,0.,1.)

    def test_primary_target_stops_at_first_hit(self):
        n=39;score=FrozenScore(np.full(n,3.),np.ones(n))
        follow=np.r_[np.full(35,2.5),np.full(4,2.1)]
        oracle=uq.PassiveTaskOracle(np.full(n,2.9),follow,np.ones(n),score)
        result,trace=uq.run_acquisition(oracle,2.,"rank_cost","correct",1)
        self.assertEqual(result["target_success"],1)
        self.assertEqual(result["queries"],1)
        self.assertAlmostEqual(result["first_hit_cost"],.12)
        self.assertEqual(len(trace),1)

    def test_planning_samples_respect_observations(self):
        state=self.make_state([.6,.8,.9],[True,False,False])
        draws=uq.conditional_planning_lifetimes(state,"correct",np.random.default_rng(1),128)
        np.testing.assert_array_equal(draws[:,0],np.full(128,state.censor_or_event[0]))
        self.assertTrue(np.all(draws[:,1:]>=state.censor_or_event[None,1:]-1e-12))

    def test_already_passed_diagnostic_counterexample_keeps_n39(self):
        toy=uq.embedded_diagnostic_toy()
        rows={r["diagnostic_cap"]:r for r in toy["rows"]}
        self.assertEqual(toy["n_calibration"],39)
        self.assertEqual(rows[0.]["target_success_probability"],.5)
        self.assertEqual(rows[.2]["target_success_probability"],1.)
        self.assertTrue(all(r["max_actual_cost"]<=toy["budget"]+1e-12 for r in toy["rows"]))

    def test_vectorized_rollout_preserves_scalar_information_policy(self):
        rng=np.random.default_rng(192)
        state=self.make_state(rng.uniform(.7,1.15,39))
        state.features=rng.choice([-1,1],39)
        lives=uq.conditional_planning_lifetimes(state,"correct",rng,12)
        candidates=[(0,.1,"diagnostic"),(2,.2,"target")]
        for budget in [3.,6.]:
            successes,costs=uq.vectorized_rank_rollouts(state,lives,candidates,budget,.02,.8,.1)
            for i,action in enumerate(candidates):
                for j,life in enumerate(lives):
                    success,cost=uq._rank_rollout(state,life,action,budget,.02,.8,.1)
                    self.assertEqual(successes[i,j],success)
                    self.assertAlmostEqual(costs[i,j],cost,places=12)


if __name__=="__main__":unittest.main()
