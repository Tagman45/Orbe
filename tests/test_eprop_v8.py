from pathlib import Path
import math
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snn_brain_v8 import NetworkConfig, SNNBrainV8


def brain_fixture(recurrent=True, **opts):
    cfg = dict(profile="custom", n_input=1, n_steps=4, n_hidden=2, n_output=2,
               recurrent=recurrent, use_eprop=True, use_amp=False, device="cpu", lr=.02)
    brain = SNNBrainV8(NetworkConfig(**(cfg | opts)))
    layer = brain.hidden_layer
    with torch.no_grad():
        layer.W_in.copy_(torch.tensor([[.78, .68], [.29, .20]]))
        layer.bias.zero_()
        if layer.W_rec is not None:
            layer.W_rec.copy_(torch.tensor([[0., .12], [.18, 0.]]))
        head = brain.decoders_dict["classification"].readout
        head.weight.copy_(torch.tensor([[.25, .10], [-.20, .04]]))
        head.bias.zero_()
    return brain


class EPropTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor([[[1., 1., 0., 1.], [1., 0., 1., 1.]]])
        self.y = torch.tensor([1])

    def test_features_match_alif_forward(self):
        brain = brain_fixture()
        layer = brain.hidden_layer
        with torch.no_grad():
            spikes, _ = layer(self.x, training=False)
            rates, elig = layer.eprop_features(self.x)
        torch.testing.assert_close(rates, spikes.mean(-1), rtol=0, atol=0)
        self.assertEqual(elig.shape, (1, 5, 2))
        self.assertGreater(float(elig.abs().sum()), 0.)
        self.assertFalse(elig.requires_grad)

    def test_single_step_local_gradient_matches_surrogate_backprop(self):
        for mode in ("a2sg", "atan", "fast_sigmoid"):
            with self.subTest(mode=mode):
                brain = brain_fixture(recurrent=False, surrogate=mode)
                layer = brain.hidden_layer
                one = self.x[:, :, :1]
                before = layer.W_in.detach().clone()
                dec = brain.decoders_dict["classification"]
                hidden, _ = layer(one, training=True)
                torch.nn.functional.cross_entropy(dec(hidden), self.y).backward()
                grad = layer.W_in.grad.clone()
                trained = [layer.W_in, layer.bias, dec.readout.weight, dec.readout.bias]
                norm = float(torch.stack([p.grad.norm() for p in trained]).norm())
                scale = brain.cfg.lr / max(1.0, norm)
                with patch.object(brain, "_encode_all", return_value=one):
                    brain.learn_eprop(None, self.y)
                torch.testing.assert_close(layer.W_in, before - scale * grad)

    def test_sequence_updates_recurrent_input_and_readout_without_backward(self):
        brain = brain_fixture()
        layer = brain.hidden_layer
        head = brain.decoders_dict["classification"].readout
        weights = (layer.W_in, layer.W_rec, head.weight)
        before = [w.detach().clone() for w in weights]
        with patch.object(brain, "_encode_all", return_value=self.x):
            with patch.object(torch.Tensor, "backward", side_effect=AssertionError("BPTT")):
                loss = brain.learn_eprop(None, self.y)
        self.assertTrue(math.isfinite(loss))
        for w, old in zip(weights, before):
            self.assertGreater(float((w.detach() - old).abs().sum()), 0.)
        self.assertTrue(torch.equal(layer.W_rec.diag(), before[1].diag()))
        self.assertEqual(brain.full_diagnostic()["train_steps"], 1)
        self.assertIsNone(layer.log_beta.grad)

    def test_reward_mute_and_invalid_inputs_do_not_change_parameters(self):
        brain = brain_fixture()
        before = [p.detach().clone() for p in brain.parameters()]
        with patch.object(brain, "_encode_all", return_value=self.x):
            self.assertTrue(math.isfinite(brain.learn_eprop(None, self.y, reward_signal=-1.)))
            with self.assertRaisesRegex(ValueError, "reward_signal"):
                brain.learn_eprop(None, self.y, reward_signal=float("nan"))
            with self.assertRaisesRegex(ValueError, "classe"):
                brain.learn_eprop(None, torch.tensor([3]))
        self.assertTrue(all(torch.equal(p, old) for p, old in zip(brain.parameters(), before)))
        self.assertEqual(brain.full_diagnostic()["train_steps"], 0)

    def test_zero_eligibility_ablation_leaves_hidden_weights_unchanged(self):
        brain = brain_fixture()
        layer = brain.hidden_layer
        head = brain.decoders_dict["classification"].readout
        rates, elig = layer.eprop_features(self.x)
        old_in = layer.W_in.detach().clone()
        old_rec = layer.W_rec.detach().clone()
        old_head = head.weight.detach().clone()
        with patch.object(brain, "_encode_all", return_value=self.x), \
                patch.object(layer, "eprop_features", return_value=(rates, torch.zeros_like(elig))):
            brain.learn_eprop(None, self.y)
        self.assertTrue(torch.equal(old_in, layer.W_in))
        self.assertTrue(torch.equal(old_rec, layer.W_rec))
        self.assertGreater(float((head.weight.detach() - old_head).abs().sum()), 0.)

    def test_public_scalar_path_and_disabled_opt_in(self):
        brain = brain_fixture()
        with patch.object(torch.Tensor, "backward", side_effect=AssertionError("BPTT")):
            self.assertTrue(math.isfinite(brain.learn_eprop([.9], self.y)))
        with self.assertRaisesRegex(RuntimeError, "use_eprop"):
            brain_fixture(use_eprop=False).learn_eprop([.9], self.y)


if __name__ == "__main__":
    unittest.main()
