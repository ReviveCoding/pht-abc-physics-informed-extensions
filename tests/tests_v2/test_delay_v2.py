import unittest
import numpy as np

from pht_abc_pinn_v2 import delay


class ManualTimer:
    def __init__(self):self.time=0.
    def __call__(self):return self.time
    def advance(self,seconds):self.time+=seconds


class DelayContracts(unittest.TestCase):
    def test_scalar_cdf_rejects_nonscalar_and_invalid(self):
        for value in [[.5],np.nan,np.inf,-.01,1.01]:
            with self.assertRaises(ValueError):delay.scalar_cdf(value)
        self.assertEqual(delay.scalar_cdf(np.array(.5)),.5)

    def test_common_prefix_changes_maintenance_sign(self):
        fh,fd,c=.7,.6,.4
        self.assertGreater(fh-c,0)
        self.assertLess(fh-delay.operational_cost(fh,fd,c,True),0)
        self.assertAlmostEqual(delay.conditional_remaining_failure(fh,fd),.25)
        self.assertAlmostEqual(fd+(1-fd)*delay.conditional_remaining_failure(fh,fd),fh)

    def test_manufactured_uniform_cdf_rejects_stale_harm(self):
        # RUL uniform on [0,1/.035], F(20)=.7. A .1-second/PHT-unit
        # conversion and measured 1.7-second refinement move the state to 17.
        timer=ManualTimer()
        def cdf(t):timer.advance(.001);return min(1.,.035*t)
        checked=delay.completion_check("replace",.69,.4,1.7,.1,cdf,now=timer)
        self.assertTrue(checked["stale_switch"])
        self.assertFalse(checked["completion_switch"])
        fd=.035*checked["actual_completion_delay"]
        self.assertLess(.7-delay.operational_cost(.7,fd,.4,True),0)

    def test_valid_remaining_risk_switch_is_approved(self):
        timer=ManualTimer()
        checked=delay.completion_check("replace",.69,.2,.01,1.,lambda t:.035*t,now=timer)
        self.assertTrue(checked["completion_switch"])
        self.assertGreaterEqual(checked["completion_bound_delay"],checked["actual_completion_delay"])

    def test_elapsed_verification_overrun_aborts_both(self):
        timer=ManualTimer()
        def slow_cdf(t):timer.advance(.021);return .1
        checked=delay.completion_check("replace",.8,.2,0.,1.,slow_cdf,now=timer)
        self.assertTrue(checked["verification_overrun"])
        self.assertFalse(checked["stale_switch"] or checked["completion_switch"])
        self.assertAlmostEqual(checked["actual_completion_seconds"],.021)

    def test_commit_overrun_aborts_and_records_sunk_time(self):
        timer=ManualTimer()
        def slow_commit(proposed):timer.advance(.0002);return {"prepared":True}
        checked=delay.completion_check("replace",.8,.2,.1,1.,lambda t:.1,now=timer,commit=slow_commit)
        self.assertTrue(checked["commit_overrun"])
        self.assertFalse(checked["completion_switch"] or checked["stale_switch"])
        self.assertAlmostEqual(checked["actual_completion_seconds"],.1002)

    def test_deadline_and_continuation_do_not_switch(self):
        timer=ManualTimer()
        a=delay.completion_check("replace",.8,.2,.03,.001,lambda t:.1,now=timer)
        self.assertTrue(a["actual_deadline"])
        self.assertFalse(a["stale_switch"] or a["completion_switch"])
        b=delay.completion_check("operate",.1,.8,.001,1.,lambda t:.1,now=timer)
        self.assertFalse(b["stale_switch"] or b["completion_switch"])

    def test_earliest_resolution_and_unresolved_last_cost(self):
        common={"case_id":"a","method":"m","decision_threshold":.2}
        traces=[{**common,"step":0,"resolved":False,"decision":"unresolved","cumulative_seconds":.1},
                {**common,"step":1,"resolved":True,"decision":"replace","cumulative_seconds":.2},
                {**common,"step":2,"resolved":True,"decision":"replace","cumulative_seconds":.3}]
        self.assertEqual(delay.select_initial_rows(traces)[0]["step"],1)
        for row in traces:row["resolved"]=False
        selected=delay.select_initial_rows(traces)[0]
        self.assertEqual(selected["step"],2)
        self.assertEqual(selected["decision"],"unresolved")


if __name__=="__main__":unittest.main()
