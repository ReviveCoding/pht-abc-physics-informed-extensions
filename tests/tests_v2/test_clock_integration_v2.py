"""Checks of the scientific contracts used by the follow-up conclusions."""
import math
import unittest

import numpy as np

from pht_abc_pinn.clock import Computation,Outcome,generate_cases,evaluate_computation
from pht_abc_pinn.integration import OrderModel,build_graph,exact_reference
from pht_abc_pinn_v2 import clock,integration


class ClockFollowupContracts(unittest.TestCase):
    def test_vectorized_values_match_independent_scalar_enumeration(self):
        for case in generate_cases(15,884):
            packed=clock.pack_case(case)
            for delay in (0.,.05,.4):
                exact=np.asarray([clock.delayed_value(q,case["deadline"],case["hazards"],delay)["net_gains"]
                                  for q in case["queries"]])
                np.testing.assert_allclose(clock.vector_values(packed,delay),exact,atol=1e-14,rtol=1e-13)
            for q,value in zip(case["queries"],clock.vector_values(packed)):
                np.testing.assert_allclose(value,evaluate_computation(q,case["deadline"],case["hazards"])["net_gains"],atol=1e-14)

    def test_minimum_completion_not_mean_controls_admission(self):
        q=Computation((Outcome((.1,),.01,(1.,),(0.,)),Outcome((.9,),10.,(1.,),(0.,))),.02,.03)
        self.assertTrue(clock.admissible(q,.1))
        self.assertFalse(clock.admissible(q,.1,.05))

    def test_no_op_after_selection_still_pays_actual_cost(self):
        value=clock.delayed_value(None,.2,(0.,0.),delay=.1)
        np.testing.assert_array_equal(value["operational_gains"],[0.,0.])
        np.testing.assert_allclose(value["net_gains"],[-.002,-.002])

    def test_larger_selector_delay_is_worse_under_declared_cost_condition(self):
        for case in generate_cases(20,885):
            values=np.asarray([clock.vector_values(clock.pack_case(case),d) for d in (0.,.03,.12,.6)])
            self.assertTrue(np.all(np.diff(values,axis=0)<=1e-13))

    def test_finite_sample_calibration_rank_and_infinite_small_sample(self):
        self.assertEqual(clock.conformal_upper_quantile(np.arange(39),.1),35.)
        self.assertTrue(math.isinf(clock.conformal_upper_quantile([1.,2.],.1)))


class IntegrationFollowupContracts(unittest.TestCase):
    def setUp(self):
        self.model=OrderModel(kinds=("A","B","B"),amounts=(.5,.4,.6),
                              thetas=(.7,1.2),prior=(.4,.6),failure_threshold=1.5)
        self.obs=[{"id":"start","step":1,"value":.45},{"id":"end","step":3,"value":1.5}]

    def test_sign_lp_bounds_unnormalized_exact_margin(self):
        reference=exact_reference(self.model,self.obs)
        graph=build_graph(self.model,self.obs,.1)
        for threshold in (.2,.5,.8):
            margin=reference["evidence"]*(reference["failure_probability"]-threshold)
            for selected in ([],None):
                result=integration.margin_lp(graph,threshold,selected)
                self.assertLessEqual(result["lower_margin"],margin+1e-9)
                self.assertGreaterEqual(result["upper_margin"],margin-1e-9)

    def test_two_individually_unhelpful_constraints_resolve_together(self):
        example=integration.complementarity_example()["bounds"]
        for name in ("none","left_only","right_only"):
            self.assertEqual(example[name]["decision"],"unresolved")
        self.assertEqual(example["both"]["decision"],"maintain")

    def test_nested_support_refinement_conserves_mass_and_encloses_reference(self):
        support=integration.enumerate_prior_support(self.model)
        reference=integration.support_reference(support,self.model,self.obs)["probability"]
        for event_first in (False,True):
            trace=integration.adaptive_support_bounds(support,self.model,self.obs,max_cells=12,event_first=event_first)
            for i,row in enumerate(trace):
                self.assertAlmostEqual(row["prior_mass"],1.,places=13)
                self.assertLessEqual(row["lower"],reference+1e-11)
                self.assertGreaterEqual(row["upper"],reference-1e-11)
                if i:
                    self.assertGreaterEqual(row["lower"],trace[i-1]["lower"])
                    self.assertLessEqual(row["upper"],trace[i-1]["upper"])

    def test_common_likelihood_scaling_does_not_change_posterior(self):
        support=integration.enumerate_prior_support(self.model)
        stable=integration.support_reference(support,self.model,self.obs)["probability"]
        ordinary=exact_reference(self.model,self.obs)["failure_probability"]
        self.assertAlmostEqual(stable,ordinary,places=13)
        remote=[{"id":"far","step":3,"value":100.}]
        reference=integration.support_reference(support,self.model,remote)
        self.assertTrue(math.isfinite(reference["log_evidence"]))
        self.assertTrue(0<=reference["probability"]<=1+1e-12)

    def test_exact_semantic_aggregation_and_subset_only_counterexample(self):
        support=integration.enumerate_prior_support(self.model)
        audit=integration.aggregation_audit(support,self.model,self.obs)
        self.assertLess(audit["posterior_difference"],1e-12)
        self.assertTrue(audit["subset_only_merging_invalid"])

    def test_duplicate_evidence_is_rejected_in_new_path(self):
        support=integration.enumerate_prior_support(self.model)
        with self.assertRaises(ValueError):
            integration.support_reference(support,self.model,[self.obs[0],self.obs[0]])
        with self.assertRaises(ValueError):
            integration.adaptive_support_bounds(support,self.model,[self.obs[0],self.obs[0]])


if __name__=="__main__":
    unittest.main()
