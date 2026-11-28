import unittest
from unittest.mock import patch
import torch
from tools.experiment_utils import build_model, load_config, MODEL_TYPES


def config():
    cfg = dict(load_config('config/mnist_gate_ablation.yaml')['model_params'])
    cfg.update(down_channels=[32, 32], mid_channels=[32, 32], down_sample=[True],
               time_emb_dim=32, num_down_layers=1, num_mid_layers=1, num_up_layers=1)
    return cfg


class ClassicalNoGateTests(unittest.TestCase):
    def test_registration_order(self):
        self.assertEqual(tuple(MODEL_TYPES), ('unet', 'quantum', 'quantum_nogate',
                         'quantum_fixedgate', 'classical_mlp_gate', 'classical_mlp_nogate'))

    def test_paired_initialization_and_removed_gate(self):
        torch.manual_seed(42)
        gated = build_model('classical_mlp_gate', config(), 'cpu')
        rng = torch.get_rng_state()
        torch.manual_seed(42)
        additive = build_model('classical_mlp_nogate', config(), 'cpu')
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertFalse(hasattr(additive.quantum_bottleneck, 'gate'))
        self.assertFalse(any('.gate.' in k for k in additive.state_dict()))
        for k, v in additive.state_dict().items():
            torch.testing.assert_close(v, gated.state_dict()[k], rtol=0, atol=0)
        n = lambda m: sum(p.numel() for p in m.parameters())
        self.assertEqual(n(gated)-n(additive), n(gated.quantum_bottleneck.gate))
        self.assertEqual(n(additive.quantum_bottleneck.vqc), 8)
        with self.assertRaises(RuntimeError):
            additive.load_state_dict(gated.state_dict(), strict=True)

    def test_additive_formula_and_no_time_input_to_bottleneck(self):
        block = build_model('classical_mlp_nogate', config(), 'cpu').quantum_bottleneck
        x = torch.randn(2, 32, 4, 4)
        t = torch.randn(2, 32)
        captured = []
        handle = block.fuse.register_forward_hook(lambda m, a, out: captured.append(out))
        y = block(x, t)
        handle.remove()
        torch.testing.assert_close(y, x + captured[0])
        torch.testing.assert_close(y, block(x, t + 100))
        self.assertFalse(hasattr(block, 'last_g'))

    def test_forward_backward_and_roundtrip(self):
        torch.manual_seed(42)
        model = build_model('classical_mlp_nogate', config(), 'cpu')
        x = torch.randn(2, 1, 8, 8)
        # The classical model must never execute the quantum circuit.
        with patch('models.vqc_layer.circuit', side_effect=AssertionError('Unexpected VQC execution')):
            y = model(x, torch.tensor([1, 10]))
        self.assertEqual(y.shape, x.shape)
        y.square().mean().backward()
        for name, p in model.quantum_bottleneck.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
            self.assertGreater(p.grad.abs().sum().item(), 0, name)
        restored = build_model('classical_mlp_nogate', config(), 'cpu')
        restored.load_state_dict(model.state_dict(), strict=True)
        model.eval(); restored.eval()
        with torch.no_grad():
            torch.testing.assert_close(model(x, torch.tensor([1, 10])), restored(x, torch.tensor([1, 10])))


if __name__ == '__main__':
    unittest.main()
