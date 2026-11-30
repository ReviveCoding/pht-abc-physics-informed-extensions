"""Tests of family selection, censored score dominance and observation limits."""
import unittest
import numpy as np
from pht_abc_pinn_v3 import uq


class FiniteFamilyUQ(unittest.TestCase):
    def family(self, prediction, scale=None):
        f=np.asarray(prediction,float)
        if f.ndim==1:f=f[:,None]
        s=np.ones_like(f) if scale is None else np.asarray(scale,float)
        return uq.FrozenFamily(f,s,tuple(map(str,range(f.shape[1]))),"fixed-plan")

    def test_signed_score_is_not_clipped(self):
        family=self.family([[1.,2.],[2.,3.]])
        np.testing.assert_array_equal(family.scores([3.,4.]),[[-2.,-1.],[-2.,-1.]])

    def test_small_sample_requires_infinite_quantile(self):
        family=self.family(np.ones((4,2)))
        q=uq.family_quantiles(family,np.ones(4),.1)
        self.assertTrue(np.all(np.isposinf(q)))
        np.testing.assert_array_equal(uq.lower_bounds([5.,6.],[1.,2.],q),[0.,0.])
        oracle=uq.PassiveFamilyOracle(family,np.full(4,10.),np.zeros(4))
        result,trace=uq.run_acquisition(oracle,[5.,6.],[1.,2.],100.,1.)
        self.assertEqual(result["stop_reason"],"rank_exceeds_n");self.assertFalse(trace)

    def test_quantile_dominance_and_exact_horizon_equivalence(self):
        rng=np.random.default_rng(5181)
        for mode in ["max","bonferroni"]:
            for _ in range(100):
                f=rng.uniform(1,20,(39,4));s=rng.uniform(.1,3,(39,4))
                lives=rng.uniform(0,20,39);a=lives*rng.random(39)
                family=self.family(f,s);tf=rng.uniform(1,20,4);ts=rng.uniform(.1,3,4);h=5.
                upper=uq.family_quantiles(family,a,.1,mode)
                full=uq.family_quantiles(family,lives,.1,mode)
                self.assertTrue(np.all(upper>=full))
                tasks=uq.threshold_tasks(family,tf,ts,h,.1,mode)
                target=any(k<=len(a) and (a>=req).sum()>=k for req,k,_,_ in tasks)
                self.assertEqual(target,uq.lower_bounds(tf,ts,upper).max()>=h)

    def test_duplicates_preserve_entire_policy(self):
        rng=np.random.default_rng(99);f=rng.uniform(3,5,(39,1));lives=rng.uniform(2,6,39);follow=np.full(39,2.)
        outcomes=[]
        for copies in [1,3]:
            family=self.family(np.repeat(f,copies,axis=1))
            oracle=uq.PassiveFamilyOracle(family,lives,follow)
            result,trace=uq.run_acquisition(oracle,np.full(copies,4.),np.ones(copies),20.,2.,policy="random",seed=4)
            outcomes.append((result["best_lower"],result["cost"],result["success"],[(r["index"],r["planned_duration"]) for r in trace]))
        self.assertEqual(outcomes[0],outcomes[1])

    def test_expanding_family_raises_quantile_but_not_necessarily_bound(self):
        f=np.column_stack([np.full(39,2.),np.full(39,20.)]);lives=np.ones(39)
        one=self.family(f[:,:1]);two=self.family(f)
        q1=uq.family_quantiles(one,lives)[0];q2=uq.family_quantiles(two,lives)[0]
        self.assertGreater(q2,q1)
        self.assertLess(uq.lower_bounds([3.],[1.],[q2])[0],uq.lower_bounds([3.],[1.],[q1])[0])

    def test_zero_horizon_is_rejected(self):
        family=self.family(np.ones((39,1)))
        with self.assertRaises(ValueError):uq.threshold_tasks(family,[2.],[1.],0.)

    def test_interval_failure_uses_left_endpoint_and_measurement_provenance(self):
        family=self.family([[10.]])
        state=uq.FamilyState(family,np.array([2.]),np.array([False]))
        state.apply_interval_report(0,4.,7.,measured_at=7.,arrived_at=10.)
        self.assertEqual(state.lower[0],4.)
        self.assertTrue(state.failed[0])
        self.assertEqual(family.scores(state.lower)[0,0],6.)
        with self.assertRaises(ValueError):state.apply_interval_report(0,1.,3.,measured_at=3.,arrived_at=11.)
        self.assertEqual(state.lower[0],4.)

    def test_frozen_future_plan_and_scale(self):
        family=self.family(np.full((39,1),3.))
        with self.assertRaises(ValueError):family.scale[0,0]=2.
        with self.assertRaises(ValueError):family.assert_compatible(plan_id="changed",version=family.version,origin=0.)
        oracle=uq.PassiveFamilyOracle(family,np.full(39,4.),np.zeros(39))
        with self.assertRaises(ValueError):oracle.observe(0,.1,1.,plan_id="changed")

    def test_admission_uses_worst_case_cost_even_if_early_failure(self):
        family=self.family([[3.]])
        oracle=uq.PassiveFamilyOracle(family,[1.1],[1.],setup=.02)
        with self.assertRaises(ValueError):oracle.observe(0,.5,.3)
        self.assertAlmostEqual(oracle.observe(0,.5,.52),.12)
        self.assertTrue(oracle.state.failed[0])

    def test_stops_on_first_physical_target(self):
        family=self.family(np.full((39,2),3.))
        follow=np.r_[np.full(35,2.5),np.full(4,2.1)]
        oracle=uq.PassiveFamilyOracle(family,np.full(39,2.9),follow)
        result,trace=uq.run_acquisition(oracle,[3.,3.],[1.,1.],2.,2.2)
        self.assertEqual(result["queries"],1);self.assertAlmostEqual(result["cost"],.12)
        checks,_,_=uq.audit_path(family,np.full(39,2.9),3.,result["initial_lower"],trace,oracle.state,[3.,3.],[1.,1.],2.,2.2,"max")
        self.assertEqual(sum(v for k,v in checks.items() if k!="states_checked"),0)

    def test_irreversible_failures_and_cost_lower_bound(self):
        family=self.family(np.full((39,1),3.))
        tasks=uq.threshold_tasks(family,[3.],[1.],2.2)
        state=uq.FamilyState(family,np.r_[np.full(35,2.5),np.full(4,2.1)],np.r_[np.zeros(35,bool),np.ones(4,bool)])
        self.assertEqual(uq.feasibility_tasks(state,tasks,100.)["reason"],"irreversible_failures")
        state.failed[:]=False
        self.assertEqual(uq.feasibility_tasks(state,tasks,.1)["reason"],"cost_lower_bound")


if __name__=="__main__":unittest.main()
