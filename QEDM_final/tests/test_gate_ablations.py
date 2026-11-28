import unittest
import torch
from models.quantum_bottleneck import QuantumBottleneckVQC
from tools.experiment_utils import build_model, load_config


class GateAblationTests(unittest.TestCase):
    def make(self, mode):
        torch.manual_seed(42)
        return QuantumBottleneckVQC(12, 16, 0.5, fusion_mode=mode)

    def test_fusion_values_and_time_independence(self):
        x = torch.randn(2, 12, 2, 2)
        t = torch.randn(2, 16)
        for mode in ('time', 'fixed', 'nogate'):
            with self.subTest(mode=mode):
                module = self.make(mode)
                captured = []
                handle = module.fuse.register_forward_hook(lambda m, a, out: captured.append(out))
                actual = module(x, t)
                fused = captured[0]
                if mode == 'nogate':
                    expected = x + fused
                else:
                    g = module.gate(t).view(-1, 1, 1, 1) if mode == 'time' else 0.5
                    expected = x + g * (fused - x)
                    self.assertEqual(module.last_g_vector.shape, (2,))
                torch.testing.assert_close(actual, expected)
                if mode == 'fixed':
                    torch.testing.assert_close(actual, module(x, t + 100))
                    self.assertFalse(hasattr(module, 'gate'))
                handle.remove()

    def test_strict_checkpoint_contract_and_shared_initialization(self):
        time, fixed, nogate = [self.make(m) for m in ('time', 'fixed', 'nogate')]
        for other in (fixed, nogate):
            for key in ('vqc.weights', 'fc.weight', 'fuse.weight'):
                torch.testing.assert_close(time.state_dict()[key], other.state_dict()[key])
        for flag, module in ((True, time), (False, nogate)):
            legacy = QuantumBottleneckVQC(12, 16, 0.5, use_gate=flag)
            legacy.load_state_dict(module.state_dict(), strict=True)
            self.assertEqual(set(legacy.state_dict()), set(module.state_dict()))
        for mode, module in (('fixed', fixed),):
            self.make(mode).load_state_dict(module.state_dict(), strict=True)
            with self.assertRaises(RuntimeError):
                module.load_state_dict(nogate.state_dict(), strict=True)

    def test_model_factory_forward_backward(self):
        config = dict(load_config('config/mnist_gate_ablation.yaml')['model_params'])
        config.update(down_channels=[32, 32], mid_channels=[32, 32],
                      down_sample=[True], time_emb_dim=32,
                      num_down_layers=1, num_mid_layers=1, num_up_layers=1)
        for name in ('quantum_fixedgate',):
            model = build_model(name, config, 'cpu')
            x = torch.randn(2, 1, 8, 8)
            out = model(x, torch.tensor([1, 10]))
            self.assertEqual(out.shape, x.shape)
            out.square().mean().backward()
            self.assertTrue(torch.isfinite(model.quantum_bottleneck.vqc.weights.grad).all())


if __name__ == '__main__':
    unittest.main()
