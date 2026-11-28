"""Run: python -m unittest discover -s tests -p test_quantum_projection.py -v"""
import unittest
import torch
from models.quantum_bottleneck import QuantumBottleneckVQC


class QuantumProjectionTests(unittest.TestCase):
    def test_legacy_checkpoint_and_explicit_architecture_mismatch(self):
        legacy = QuantumBottleneckVQC(12, 16, 0.5)
        explicit = QuantumBottleneckVQC(12, 16, 0.5, quantum_input_mode='first4')
        explicit.load_state_dict(legacy.state_dict(), strict=True)
        self.assertFalse(any('input_projection' in k for k in legacy.state_dict()))
        projected = QuantumBottleneckVQC(12, 16, 0.5, quantum_input_mode='projected')
        with self.assertRaises(RuntimeError):
            projected.load_state_dict(legacy.state_dict(), strict=True)

    def test_all_carrier_channels_receive_quantum_branch_gradients(self):
        torch.manual_seed(12)
        module = QuantumBottleneckVQC(12, 16, 0.5, quantum_input_mode='projected')
        # Deterministic nonzero angles avoid stationary points of the circuit.
        with torch.no_grad():
            module.input_projection.weight.fill_(0.1)
            module.input_projection.bias.fill_(0.2)
            module.vqc.weights.fill_(0.05)
        q = torch.full((2, 6, 2, 2), 0.3, requires_grad=True)
        angles = module.input_projection(q.mean(dim=(2, 3)))
        module.vqc(angles[:, :, None, None]).sum().backward()
        self.assertTrue(torch.isfinite(q.grad).all())
        self.assertTrue((q.grad.abs().sum(dim=(0, 2, 3)) > 0).all())
        self.assertTrue((module.input_projection.weight.grad.abs().sum(dim=0) > 0).all())
        self.assertIsNotNone(module.vqc.weights.grad)

    def test_both_fusion_modes_forward_backward_and_checkpoint_roundtrip(self):
        for gated in (True, False):
            with self.subTest(gated=gated):
                torch.manual_seed(7)
                module = QuantumBottleneckVQC(12, 16, 0.5, gated, 'projected')
                x = torch.randn(2, 12, 2, 2, requires_grad=True)
                t = torch.randn(2, 16)
                actual = module(x, t)
                self.assertEqual(actual.shape, x.shape)
                actual.square().mean().backward()
                self.assertTrue(torch.isfinite(x.grad).all())
                grad = module.input_projection.weight.grad
                self.assertIsNotNone(grad)
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(grad.abs().sum().item(), 0)
                other = QuantumBottleneckVQC(12, 16, 0.5, gated, 'projected')
                other.load_state_dict(module.state_dict(), strict=True)
                torch.testing.assert_close(actual.detach(), other(x.detach(), t))

    def test_parameter_count_and_invalid_mode(self):
        old = QuantumBottleneckVQC(128, 256, 0.3)
        new = QuantumBottleneckVQC(128, 256, 0.3, quantum_input_mode='projected')
        count = lambda m: sum(p.numel() for p in m.parameters())
        self.assertEqual(count(new) - count(old), 38 * 4 + 4)
        with self.assertRaises(ValueError):
            QuantumBottleneckVQC(12, 16, 0.5, quantum_input_mode='typo')


if __name__ == '__main__':
    unittest.main()
