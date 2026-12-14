from pathlib import Path
import math
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snn_brain_v8 import ABNLayer, EligibilityTracer, NetworkConfig, RSNNLayer, SNNBrainV8


class V8RuntimeTests(unittest.TestCase):
    def config(self, **kw):
        defaults = dict(profile="custom", n_hidden=8, n_steps=4, device="cpu",
                        use_amp=False, use_24_sparsity=False)
        return NetworkConfig(**(defaults | kw))

    def test_abn_and_lif_use_the_adapted_threshold(self):
        def abn():
            return ABNLayer(1, w_mg=0, w_trg=.1, w_se=0, device=torch.device("cpu"))

        def lif():
            model = RSNNLayer(1, 1, self.config(theta_inc=.1), recurrent=False)
            with torch.no_grad():
                model.W_in.fill_(1)
                model.bias.zero_()
            return model

        x = torch.tensor([[[1.20, 1.05, 1.30]], [[0., 1.05, 1.30]]])
        expected = torch.tensor([[[1., 0., 1.]], [[0., 1., 1.]]])
        for kind, build in (("abn", abn), ("lif", lif)):
            layer = build()
            for training in (True, False):
                with self.subTest(kind=kind, training=training):
                    out = layer(x, training=training)
                    if isinstance(out, tuple):
                        out = out[0]
                    torch.testing.assert_close(out, expected, rtol=0, atol=0)

    def test_scalar_width_roundtrip_and_validation(self):
        cfg = self.config(n_input=3, encoders=["scalar"], decoders=["classification"])
        self.assertEqual(NetworkConfig.from_dict(cfg.to_dict()).n_input, 3)
        brain = SNNBrainV8(cfg, n_input=5)
        self.assertEqual(brain.cfg.n_input, 5)
        self.assertEqual(brain.encoders_dict["scalar"].n_input, 5)
        self.assertIn("action", brain.think([.2] * 5))
        with tempfile.TemporaryDirectory() as d:
            p = str(Path(d) / "v8.pt")
            brain.save(p)
            loaded = SNNBrainV8.load(p, device=torch.device("cpu"))
            self.assertEqual(loaded.cfg.n_input, 5)
            self.assertIn("action", loaded.think([.2] * 5))
        with self.assertRaisesRegex(ValueError, "expected 5"):
            brain.think([.2] * 4)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            self.config(n_input=0)

    def test_inference_then_repeat_training_all_neuron_types(self):
        for kind in ("alif", "abn", "lif"):
            with self.subTest(neuron=kind):
                brain = SNNBrainV8(self.config(n_input=3, neuron_type=kind))
                x = [.8, .2, .4]
                torch.manual_seed(2026)
                brain.think(x)
                for _ in range(2):
                    self.assertTrue(math.isfinite(brain.learn_supervised(x, 1)))
                self.assertEqual(brain.full_diagnostic()["train_steps"], 2)

    def test_missing_modality_retains_width_and_reserved_concat_channels(self):
        x = {"scalar": [.2, .4, .8]}
        for mode, width in (("taaf", 64), ("concat", 70)):
            with self.subTest(mode=mode):
                brain = SNNBrainV8(self.config(n_input=3, encoders=["dvs","scalar"],
                                              fusion_mode=mode, dvs_height=8, dvs_width=8))
                encoded = brain._encode_all(x)
                self.assertEqual(encoded.shape, (1, width, 4))
                self.assertEqual(brain._encode_all({}).shape, (1, width, 4))
                self.assertIn("action", brain.think(x))
                if mode == "concat":
                    self.assertEqual(int(encoded[:, :64].count_nonzero()), 0)
                    self.assertGreater(int(encoded[:, 64:].count_nonzero()), 0)

    def test_eligibility_tracer_zero_and_known_outer_product(self):
        tracer = EligibilityTracer(2, 2, n_cascade=3, device=torch.device("cpu"))
        weight = torch.nn.Parameter(torch.zeros(2, 2))
        signal = torch.tensor([[2., -1.]])
        torch.testing.assert_close(tracer.compute_update(signal, weight), weight.detach())
        tracer.update(torch.tensor([[1., 3.]]), torch.tensor([[0., 1.]]))
        torch.testing.assert_close(tracer.compute_update(signal, weight),
                                   torch.tensor([[2., -1.], [6., -3.]]))
        tracer.reset(1)
        torch.testing.assert_close(tracer.compute_update(signal, weight), weight.detach())


if __name__ == "__main__":
    unittest.main()
