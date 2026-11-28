"""Regression tests for the optimized quantum path.

Run with:
    python -m unittest tests.test_quantum_equivalence
"""

import unittest

import torch

from models.quantum_bottleneck import QuantumBottleneckVQC
from models.unet_base import MidBlock
from models.vqc_layer import N_QUBITS, VQCLayer, circuit


def sequential_vqc(layer, x):
    """Reference implementation used before PennyLane batch broadcasting."""
    pooled = x.mean(dim=(2, 3))[:, :N_QUBITS]
    outputs = []
    for sample in pooled:
        outputs.append(torch.stack(circuit(sample, layer.weights)).to(x.dtype))
    return torch.stack(outputs, dim=0)


def reference_bottleneck(module, x, t_emb):
    q, rest = torch.split(
        x, [module.q_channels, module.rest_channels], dim=1
    )
    q_feat = sequential_vqc(module.vqc, q)
    q_feat = module.fc(q_feat)
    q_feat = q_feat[:, :, None, None].expand_as(q)
    out = module.fuse(torch.cat([q_feat, rest], dim=1))
    if module.use_gate:
        g = module.gate(t_emb).view(-1, 1, 1, 1)
        return x + g * (out - x)
    return out + x


class QuantumEquivalenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_batched_vqc_matches_sequential_forward_and_gradients(self):
        layer = VQCLayer()
        x_fast = torch.randn(3, 9, 2, 2, requires_grad=True)
        x_ref = x_fast.detach().clone().requires_grad_(True)

        fast = layer(x_fast)
        ref = sequential_vqc(layer, x_ref)
        torch.testing.assert_close(fast, ref, rtol=1e-5, atol=1e-6)

        fast.sum().backward()
        fast_weight_grad = layer.weights.grad.detach().clone()
        layer.weights.grad = None
        ref.sum().backward()

        torch.testing.assert_close(x_fast.grad, x_ref.grad, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(
            fast_weight_grad, layer.weights.grad, rtol=1e-5, atol=1e-6
        )

    def test_bottleneck_matches_reference_with_and_without_gate(self):
        for use_gate in (True, False):
            with self.subTest(use_gate=use_gate):
                module = QuantumBottleneckVQC(
                    channels=12, temb_dim=16, q_ratio=0.5, use_gate=use_gate
                )
                x = torch.randn(2, 12, 2, 2)
                t_emb = torch.randn(2, 16)
                actual = module(x, t_emb)
                expected = reference_bottleneck(module, x, t_emb)
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    def test_legacy_midblock_checkpoint_key_is_preserved(self):
        mid = MidBlock(16, 16, 32)
        state = mid.state_dict()
        self.assertIn("quantum_layer.weights", state)
        self.assertEqual(tuple(state["quantum_layer.weights"].shape), (24,))


if __name__ == "__main__":
    unittest.main()
