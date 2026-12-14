from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snn_brain_v8 import ALIFLayer, SlopedSurrogate


class AdaptiveThresholdTests(unittest.TestCase):
    def layer(self, mode="a2sg", strength=0.1):
        layer = ALIFLayer(n_neurons=1, n_input=1, recurrent=False,
                          surrogate=SlopedSurrogate(mode=mode),
                          device=torch.device("cpu"))
        with torch.no_grad():
            layer.W_in.fill_(1)
            layer.bias.zero_()
            layer.a_adapt.fill_(strength)
        return layer

    def test_activity_raises_threshold_in_training_and_inference(self):
        x = torch.tensor([[[1.20, 1.05, 1.30]], [[0.00, 1.05, 1.30]]])
        expected = torch.tensor([[[1., 0., 1.]], [[0., 1., 1.]]])
        for mode in ("a2sg", "atan", "fast_sigmoid"):
            with self.subTest(surrogate=mode):
                trained, _ = self.layer(mode)(x, training=True)
                with torch.inference_mode():
                    inferred, _ = self.layer(mode)(x, training=False)
                torch.testing.assert_close(trained, expected, rtol=0, atol=0)
                torch.testing.assert_close(inferred, expected, rtol=0, atol=0)

    def test_zero_adaptation_retains_base_threshold_including_equality(self):
        x = torch.tensor([[[1.20, 1.00, 0.99]]])
        sp, _ = self.layer(strength=0)(x)
        torch.testing.assert_close(sp, torch.tensor([[[1., 1., 0.]]]), rtol=0, atol=0)

    def test_surrogate_sends_gradient_to_adaptation_parameters(self):
        layer = self.layer()
        sp, _ = layer(torch.tensor([[[1.20, 1.05]]]), training=True)
        sp[0, 0, 1].backward()
        self.assertLess(float(layer.a_adapt.grad), 0.0)

        layer = self.layer()
        sp, _ = layer(torch.tensor([[[1.20, 1.05, 0.11]]]), training=True)
        sp[0, 0, 2].backward()
        self.assertTrue(torch.isfinite(layer.log_kappa.grad).all())
        self.assertNotEqual(float(layer.log_kappa.grad), 0.0)


if __name__ == "__main__":
    unittest.main()
