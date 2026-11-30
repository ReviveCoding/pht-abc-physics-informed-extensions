import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from pht_abc_pinn_v12 import __version__
from pht_abc_pinn_v12.common import quantile_higher
from pht_abc_pinn_v12.uq import _run_one
from pht_abc_pinn_v12.pht_faithful import select_reference_units, reindex_from_last_pht, ThreeStagePHT


class TestV12Contracts(unittest.TestCase):
    def test_version(self):
        self.assertEqual(__version__, '0.12.0')

    def test_quantile_higher(self):
        self.assertEqual(quantile_higher([1, 2, 3, 4], .75), 3.0)
        self.assertEqual(quantile_higher([4, 1, 3, 2], 1.0), 4.0)

    def test_uq_is_deterministic_and_valid(self):
        a = _run_one(12345, 'id', 10.0, 'myopic_voi')
        b = _run_one(12345, 'id', 10.0, 'myopic_voi')
        self.assertEqual(a, b)
        self.assertEqual(a['valid'], 1)
        self.assertLessEqual(a['cost'], 10.0 + 1e-12)

    def test_faithful_reference_selection_and_reindex(self):
        idx = select_reference_units([10, 30, 20, 40], .5)
        self.assertEqual(idx.tolist(), [3, 1])
        pht = reindex_from_last_pht(100.0, [1, 2, 5])
        np.testing.assert_allclose(pht, [96, 97, 100])

    def test_faithful_three_stage_input_contract(self):
        model = ThreeStagePHT.build(sensor_features=14)
        self.assertEqual(model.network1_reference_sensor_rul_to_lt.config.input_size, 15)
        self.assertEqual(model.network2_sensor_to_pht.config.input_size, 14)
        self.assertEqual(model.network3_sensor_pht_to_rul.config.input_size, 15)
        self.assertEqual(model.network3_sensor_pht_to_rul.config.hidden_size, 35)

    def test_saved_summaries_contract(self):
        import os
        root = Path(os.environ.get('PHT_ABC_V12_RESULTS', 'results/v12_reference'))
        if not root.exists():
            self.skipTest('v12 result surface not mounted')
        pht = json.loads((root/'pht'/'summary.json').read_text())
        pde = json.loads((root/'pde'/'summary.json').read_text())
        uq = json.loads((root/'uq'/'summary.json').read_text())
        vis = json.loads((root/'vision'/'summary.json').read_text())
        self.assertEqual(pht['experiment'], 'pht_multi_axis_gate')
        self.assertEqual(pde['checks']['bound_violations'], 0)
        self.assertEqual(pde['checks']['uncertified_after_fallback'], 0)
        self.assertTrue(all(x['valid'] >= .94 for x in uq['aggregate']))
        self.assertTrue(any(x['regime'] == 'joint_shift' for x in vis['coverage']))


if __name__ == '__main__':
    unittest.main()
