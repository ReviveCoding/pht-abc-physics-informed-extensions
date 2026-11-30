import unittest
from fractions import Fraction as Q
from pht_abc_pinn_v3 import operational as op


class FixedDeadline(unittest.TestCase):
    def snapshot(self,**changes):
        fields=dict(posterior_version="p1",history_version="h1",plan_id="load1",horizon=20.,threshold=.5)
        fields.update(changes);return op.DecisionSnapshot(**fields)

    def test_survival_can_reverse_a_stale_decision(self):
        self.assertGreater(Q(3,5),Q(1,2))
        self.assertLess(op.conditional_remaining_risk(Q(3,5),Q(1,3)),Q(1,2))
        self.assertIsNone(op.certify_expiry(self.snapshot(),Q(3,5),Q(1,3),10))

    def test_before_deadline_is_valid_but_expiration_is_not_extended(self):
        snap=self.snapshot();cert=op.certify_expiry(snap,Q(4,5),Q(1,5),10)
        for delay in [0,5,10]:self.assertTrue(op.validate_completion(cert,snap,delay)["accepted"])
        self.assertFalse(op.validate_completion(cert,snap,Q(101,10))["accepted"])

    def test_each_relevant_snapshot_change_invalidates(self):
        snap=self.snapshot();cert=op.certify_expiry(snap,Q(4,5),Q(1,5),10)
        for change in [dict(posterior_version="p2"),dict(history_version="h2"),dict(plan_id="load2"),dict(horizon=21.),dict(threshold=.4)]:
            self.assertEqual(op.validate_completion(cert,self.snapshot(**change),5)["reason"],"snapshot_changed")

    def test_shared_evidence_margin_sign_and_scale_invariance(self):
        for nh,nd,z in [(8,2,10),(6,3,10),(5,0,10)]:
            margin=op.shared_mass_margin(nh,nd,z,Q(1,2))
            self.assertEqual(margin>0,op.conditional_remaining_risk(Q(nh,z),Q(nd,z))>Q(1,2))
            self.assertEqual(op.shared_mass_margin(7*nh,7*nd,7*z,Q(1,2)),7*margin)
        with self.assertRaises(ValueError):op.shared_mass_margin(1,2,3,Q(1,2))

    def test_conservative_bounds_certify_every_earlier_prefix(self):
        snap=self.snapshot();cert=op.certify_expiry(snap,Q(7,10),Q(1,5),10)
        self.assertIsNotNone(cert)
        for numerator in range(21):
            self.assertGreater(op.conditional_remaining_risk(Q(3,4),Q(numerator,100)),Q(1,2))

    def test_nonpositive_margin_and_invalid_deadline_fallback(self):
        self.assertIsNone(op.certify_expiry(self.snapshot(),Q(1,2),0,10))
        with self.assertRaises(ValueError):op.certify_expiry(self.snapshot(),Q(4,5),Q(1,5),20)

    def test_event_membership_uses_exact_stored_time(self):
        t=Q(1995,100)
        self.assertEqual(op.finite_event_mass([1994,1995],[2,3],t),5)
        self.assertEqual(op.finite_event_mass([1994,1995],[2,3],t-Q(1,10**20)),2)


if __name__=="__main__":unittest.main()
