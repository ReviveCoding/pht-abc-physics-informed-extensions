import tempfile
import unittest
from pathlib import Path

import numpy as np

from pht_abc_pinn.nn import MLP, Standardizer, mse_loss_grad, sigmoid, softplus


class TestNeuralEngine(unittest.TestCase):
    def test_manual_backprop_matches_finite_difference(self):
        rng = np.random.default_rng(42)
        model = MLP(3, [4, 3], 2, seed=7)
        x, y = rng.normal(size=(5, 3)), rng.normal(size=(5, 2))
        pred = model.forward(x)
        _, g = mse_loss_grad(pred, y)
        analytic = [v.copy() for v in model.backward(g)]
        eps = 1e-6
        for p, a in zip(model.parameters, analytic):
            for idx in np.ndindex(p.shape):
                old = p[idx]
                p[idx] = old + eps
                hi = mse_loss_grad(model.predict(x), y)[0]
                p[idx] = old - eps
                lo = mse_loss_grad(model.predict(x), y)[0]
                p[idx] = old
                self.assertAlmostEqual((hi - lo) / (2 * eps), a[idx], delta=2e-8)

    def test_training_and_checkpoint_roundtrip(self):
        x = np.linspace(-1, 1, 40)[:, None]
        y = 0.5 * x + 0.2
        model = MLP(1, [8], 1, seed=1)
        initial = mse_loss_grad(model.predict(x), y)[0]
        for _ in range(200):
            model.train_batch(x, lambda pred: mse_loss_grad(pred, y), lr=0.01)
        final = mse_loss_grad(model.predict(x), y)[0]
        self.assertLess(final, 0.01 * initial)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "checkpoint.npz"
            model.save(p)
            np.testing.assert_array_equal(model.predict(x), MLP.load(p).predict(x))

    def test_standardizer_and_stable_activations(self):
        x = np.array([[1., 2.], [1., 4.]])
        s = Standardizer.fit(x)
        np.testing.assert_allclose(s.inverse_transform(s.transform(x)), x)
        self.assertTrue(np.all(np.isfinite(softplus(np.array([-1000., 1000.])))))
        np.testing.assert_allclose(sigmoid(np.array([-1000., 1000.])), [0., 1.])


if __name__ == "__main__":
    unittest.main()
