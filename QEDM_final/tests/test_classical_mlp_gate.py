import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
import torch
from models.unet_classical_mlp import ClassicalMLP4
from models.vqc_layer import VQCLayer
from tools.experiment_utils import build_model, load_config, validate_checkpoint


def config():
    cfg = dict(load_config('config/mnist_gate_ablation.yaml')['model_params'])
    cfg.update(down_channels=[32, 32], mid_channels=[32, 32], down_sample=[True],
               time_emb_dim=32, num_down_layers=1, num_mid_layers=1, num_up_layers=1)
    return cfg


class ClassicalMLPGateTests(unittest.TestCase):
    def test_first4_gap_and_exact_parameter_budget(self):
        module = ClassicalMLP4()
        self.assertEqual(sum(p.numel() for p in module.parameters()), 8)
        self.assertEqual(sum(p.numel() for p in VQCLayer().parameters()), 8)
        x = torch.randn(2, 9, 3, 5, requires_grad=True)
        y = module(x)
        torch.testing.assert_close(y, module.net(x[:, :4].mean((2, 3))))
        changed = x.detach().clone()
        changed[:, 4:] += 100
        torch.testing.assert_close(y, module(changed))
        y.sum().backward()
        self.assertEqual(x.grad[:, 4:].abs().sum().item(), 0)
        self.assertGreater(x.grad[:, :4].abs().sum().item(), 0)

    def test_shared_parameters_and_rng_are_identical_for_paired_seed(self):
        torch.manual_seed(42)
        quantum = build_model('quantum', config(), 'cpu')
        rng = torch.get_rng_state()
        torch.manual_seed(42)
        classical = build_model('classical_mlp_gate', config(), 'cpu')
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        prefix = 'quantum_bottleneck.vqc.'
        q = {k:v for k,v in quantum.state_dict().items() if not k.startswith(prefix)}
        c = {k:v for k,v in classical.state_dict().items() if not k.startswith(prefix)}
        self.assertEqual(q.keys(), c.keys())
        for k in q:
            torch.testing.assert_close(q[k], c[k], rtol=0, atol=0)
        with self.assertRaises(RuntimeError):
            classical.load_state_dict(quantum.state_dict(), strict=True)

    def test_full_forward_backward_gate_and_checkpoint_roundtrip(self):
        torch.manual_seed(42)
        model = build_model('classical_mlp_gate', config(), 'cpu')
        model.train()
        x = torch.randn(2, 1, 8, 8)
        output = model(x, torch.tensor([1, 10]))
        self.assertEqual(output.shape, x.shape)
        output.square().mean().backward()
        block = model.quantum_bottleneck
        self.assertEqual(block.fusion_mode, 'time')
        self.assertFalse(hasattr(block, 'input_projection'))
        self.assertEqual(block.last_g_vector.shape, (2,))
        for name, p in block.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
            self.assertGreater(p.grad.abs().sum().item(), 0, name)
        restored = build_model('classical_mlp_gate', config(), 'cpu')
        restored.load_state_dict(model.state_dict(), strict=True)
        model.eval(); restored.eval()
        with torch.no_grad():
            torch.testing.assert_close(model(x, torch.tensor([1, 10])), restored(x, torch.tensor([1, 10])))
        with self.assertRaises(ValueError):
            validate_checkpoint({'model_type':'quantum', 'model_state_dict':{}}, {}, 'classical_mlp_gate', 'mnist')

    def test_rejects_projected_config(self):
        cfg = config(); cfg['quantum_input_mode'] = 'projected'
        with self.assertRaises(ValueError):
            build_model('classical_mlp_gate', cfg, 'cpu')

    def test_existing_training_and_sampling_entry_points(self):
        import yaml
        from tools import train_ddpm, sample_ddpm
        cfg = load_config('config/mnist_gate_ablation.yaml')
        cfg['model_params'] = config()
        cfg['dataset_params']['subset_size'] = 4
        cfg['train_params'].update(num_epochs=1, batch_size=2)
        cfg['diffusion_params']['num_timesteps'] = 2
        fixture = [(torch.zeros(1, 28, 28), 0) for _ in range(4)]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / 'smoke.yaml'
            path.write_text(yaml.safe_dump(cfg), encoding='utf-8')
            args = train_ddpm.make_parser().parse_args([
                '--config', str(path), '--model_type', 'classical_mlp_gate',
                '--run_id', 'smoke', '--output_dir', str(root/'runs'), '--device', 'cpu'])
            with patch.object(train_ddpm, 'get_dataset', return_value=fixture), \
                 patch.object(train_ddpm, 'save_history_plots'):
                train_ddpm.train(args)
            run = root/'runs/mnist/smoke/classical_mlp_gate'
            manifest = json.loads((run/'manifest.json').read_text())
            self.assertEqual(manifest['status'], 'complete')
            ckpt = run/'ddpm_classical_mlp_gate.pth'
            saved = torch.load(ckpt, map_location='cpu', weights_only=True)
            self.assertEqual(saved['model_type'], 'classical_mlp_gate')
            self.assertIn('quantum_bottleneck.vqc.net.0.weight', saved['model_state_dict'])
            args = sample_ddpm.make_parser().parse_args([
                '--config', str(path), '--model_type', 'classical_mlp_gate',
                '--checkpoint', str(ckpt), '--num_samples', '1', '--device', 'cpu',
                '--output_dir', str(root/'samples')])
            out = sample_ddpm.infer(args)
            self.assertEqual(len(list(out.glob('*.png'))), 1)
            self.assertEqual(json.loads((out/'manifest.json').read_text())['status'], 'complete')


if __name__ == '__main__':
    unittest.main()
