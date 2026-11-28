"""Offline regression tests; no dataset download or pretrained metric weights."""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from tools.eval_ddpm_metrics import evaluate, evaluate_experiment, inspect_pool, select_indices, improvement_percent
from tools.experiment_utils import MODEL_TYPES, batch_ranges, load_config, dataset_name, validate_image_config, validate_checkpoint


def settings():
    return dict(seed=1234, metric_seed=2020, num_runs=2, batch_size=2,
                std_ddof=0, real_count=6, fake_count=5, kid_subset_size=3,
                kid_subsets=2, isc_splits=2, prc_neighborhood=2,
                cuda=False, image_size=[28, 28])


def metrics(**kwargs):
    if kwargs['prc']:
        return {'precision': 0.8, 'recall': 0.3}
    return dict(frechet_inception_distance=12.0, kernel_inception_distance_mean=0.02,
                inception_score_mean=2.0, kernel_inception_distance_std=0.001,
                inception_score_std=0.1)


class PipelineTests(unittest.TestCase):
    def test_metric_direction_and_extractors(self):
        calls = []
        def capture(**kwargs):
            calls.append(kwargs)
            return metrics(**kwargs)
        result = evaluate('real', 'fake', settings(), capture)
        self.assertEqual(result['Precision'], 0.8)
        self.assertEqual(result['Recall'], 0.3)
        for call in calls:
            self.assertEqual((call['input1'], call['input2']), ('fake', 'real'))
        self.assertEqual(calls[0]['feature_extractor'], 'inception-v3-compat')
        self.assertTrue(calls[0]['isc'])
        self.assertEqual(calls[1]['feature_layer_prc'], 'fc2_relu')

    def test_random_streams_do_not_depend_on_global_numpy(self):
        expected = select_indices(100, 20, 42, 1, 2)
        np.random.seed(1234)
        np.random.rand(1000)
        self.assertEqual(expected, select_indices(100, 20, 42, 1, 2))
        self.assertNotEqual(expected, select_indices(100, 20, 42, 2, 2))
        self.assertNotEqual(expected, select_indices(100, 20, 42, 1, 3))

    def test_last_batch(self):
        self.assertEqual(list(batch_ranges(19, 8)), [(0, 8), (8, 8), (16, 3)])
        with self.assertRaises(ValueError):
            list(batch_ranges(0, 8))

    def test_configs_and_checkpoint_mismatch(self):
        config = load_config('config/mnist.yaml')
        self.assertEqual(dataset_name(config), 'mnist')
        validate_image_config(config, 'mnist')
        self.assertEqual(dataset_name(load_config('config/fashionmnist.yaml')), 'fashionmnist')
        with self.assertRaises(ValueError):
            validate_image_config(config, 'cifar10')
        with self.assertRaises(ValueError):
            validate_checkpoint({'model_state_dict': {}, 'dataset': 'fashionmnist'}, config, 'unet', 'mnist')

    def test_full_precision_improvement(self):
        self.assertAlmostEqual(improvement_percent(0.003014, 0.002891), 100 * (0.003014 - 0.002891) / 0.003014)
        self.assertIsNone(improvement_percent(0, -0.001))
        self.assertAlmostEqual(improvement_percent(0.4, 0.5, True), 25)

    def test_reject_grid_and_corrupt_image(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'image.png'
            Image.new('L', (56, 56)).save(path)
            with self.assertRaises(ValueError):
                inspect_pool(temp, (28, 28))
            path.write_bytes(b'not an image')
            with self.assertRaises(OSError):
                inspect_pool(temp, (28, 28))

    def test_offline_evaluation_integration(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pools = {}
            for model in MODEL_TYPES:
                pools[model] = root / model
                pools[model].mkdir()
                for index in range(10):
                    Image.new('RGB', (28, 28), (index, 20, 200)).save(pools[model] / f'{index}.png')
            dataset = [(Image.new('L', (28, 28), i), 0) for i in range(12)]
            calls = []
            def capture(**kwargs):
                calls.append(kwargs)
                self.assertEqual(len(list(Path(kwargs['input1']).glob('*.png'))), 5)
                self.assertEqual(len(list(Path(kwargs['input2']).glob('*.png'))), 6)
                with Image.open(next(Path(kwargs['input1']).glob('*.png'))) as img:
                    self.assertEqual(img.getpixel((0, 0))[1:], (20, 200))
                return metrics(**kwargs)
            output = root / 'evaluation'
            summary = evaluate_experiment(dataset, pools, output, settings(), metric_fn=capture)
            self.assertEqual(len(calls), 4 * len(MODEL_TYPES))
            self.assertEqual(summary['unet']['Precision_mean'], 0.8)
            self.assertEqual(summary['quantum']['FID_std'], 0)
            self.assertEqual(json.loads((output / 'manifest.json').read_text())['status'], 'complete')
            selections = [json.loads((output / 'run_01' / f'{model}_selection.json').read_text()) for model in MODEL_TYPES]
            self.assertTrue(all(row['real_test_indices'] == selections[0]['real_test_indices'] for row in selections))
            self.assertEqual(calls[0]['rng_seed'], 2020)
            self.assertEqual(calls[2 * len(MODEL_TYPES)]['rng_seed'], 2021)
            self.assertEqual(len(list(pools['unet'].glob('*.png'))), 10)
            # New models can be evaluated alone, preserving their RNG streams.
            subset = {m: pools[m] for m in ('quantum_fixedgate', 'classical_mlp_gate')}
            subset_output = root / 'subset_evaluation'
            subset_summary = evaluate_experiment(dataset, subset, subset_output, settings(), metric_fn=metrics)
            self.assertEqual(set(subset_summary), set(subset))
            for model in subset:
                original = json.loads((output / 'run_01' / f'{model}_selection.json').read_text())
                selected = json.loads((subset_output / 'run_01' / f'{model}_selection.json').read_text())
                self.assertEqual(original, selected)
            self.assertEqual(json.loads((subset_output / 'summary.json').read_text())['improvement_percent_vs_unet'], {})
            with self.assertRaises(FileExistsError):
                evaluate_experiment(dataset, pools, output, settings(), metric_fn=capture)
            bad = dict(settings(), fake_count=11)
            with self.assertRaises(ValueError):
                evaluate_experiment(dataset, pools, root / 'bad', bad, metric_fn=capture)


if __name__ == '__main__':
    unittest.main()
