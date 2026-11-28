"""Evaluate fixed sample pools; repeated evaluation is NOT independent training."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.experiment_utils import (
    BASE_DIR, MODEL_TYPES, LEGACY_MODEL_TYPES, create_fresh_directory, dataset_name, environment_info,
    get_dataset, load_config, new_run_id, project_path, safe_run_id,
    sha256_file, source_hashes, write_json,
)

METRICS = ('FID', 'KID', 'IS', 'Precision', 'Recall')
IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}


def select_indices(population, count, seed, run, stream):
    if not 0 < count <= population:
        raise ValueError(f'Requested {count} samples from a pool of {population}')
    rng = np.random.default_rng(np.random.SeedSequence([seed, run, stream]))
    return rng.choice(population, count, replace=False).tolist()


def inspect_pool(folder, expected_size):
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f'Missing generated image directory: {folder}')
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    records = []
    for path in files:
        with Image.open(path) as img:
            if img.size != expected_size:
                raise ValueError(f'{path}: expected single image {expected_size}, got {img.size}; do not evaluate grids')
            img.verify()
        records.append({'file': path.name, 'sha256': sha256_file(path)})
    return files, records


def save_images(images, folder):
    folder = create_fresh_directory(folder)
    for index, image in enumerate(images):
        image.convert('RGB').save(folder / f'{index:06d}.png')
    return folder


def generated_images(files):
    for path in files:
        with Image.open(path) as img:
            yield img.convert('RGB')


def evaluate(real, fake, settings, metric_fn=None):
    if metric_fn is None:
        from torch_fidelity import calculate_metrics
        metric_fn = calculate_metrics
    common = dict(input1=str(fake), input2=str(real), cuda=settings['cuda'],
                  batch_size=settings['batch_size'], num_workers=0, verbose=False,
                  rng_seed=settings['metric_seed'])
    distribution = metric_fn(
        **common, fid=True, kid=True, isc=True, prc=False,
        feature_extractor='inception-v3-compat',
        kid_subset_size=settings['kid_subset_size'], kid_subsets=settings['kid_subsets'],
        isc_splits=settings['isc_splits'],
    )
    quality = metric_fn(
        **common, fid=False, kid=False, isc=False, prc=True,
        feature_extractor='vgg16', feature_layer_prc='fc2_relu',
        prc_neighborhood=settings['prc_neighborhood'],
    )
    result = {
        'FID': float(distribution['frechet_inception_distance']),
        'KID': float(distribution['kernel_inception_distance_mean']),
        'IS': float(distribution['inception_score_mean']),
        'Precision': float(quality['precision']), 'Recall': float(quality['recall']),
        'KID_within_run_std': float(distribution['kernel_inception_distance_std']),
        'IS_within_run_std': float(distribution['inception_score_std']),
    }
    if not all(np.isfinite(value) for value in result.values()):
        raise ValueError(f'Nonfinite metric result: {result}')
    return result


def summarize(results, ddof=0):
    if ddof < 0 or ddof >= len(results):
        raise ValueError('std_ddof must be nonnegative and smaller than num_runs')
    summary = {}
    for metric in METRICS:
        values = np.array([r[metric] for r in results], dtype=float)
        summary[f'{metric}_mean'] = float(values.mean())
        summary[f'{metric}_std'] = float(values.std(ddof=ddof))
    return summary


def improvement_percent(baseline, value, higher_is_better=False):
    if baseline <= 0:
        return None
    return 100.0 * (value - baseline if higher_is_better else baseline - value) / baseline


def evaluate_experiment(dataset, pools, output, settings, metadata=None, metric_fn=None):
    """Dataset and metric_fn injection allows offline orchestration tests."""
    if not pools or any(model not in MODEL_TYPES for model in pools):
        raise ValueError('Supply at least one supported model sample pool')
    model_types = tuple(model for model in MODEL_TYPES if model in pools)
    if settings['seed'] < 0 or settings['num_runs'] <= 0 or settings['batch_size'] <= 0:
        raise ValueError('Invalid seed, num_runs, or batch_size')
    if not 0 <= settings['metric_seed'] < 2 ** 32:
        raise ValueError('metric_seed must be in [0, 2**32)')
    if not 0 <= settings['std_ddof'] < settings['num_runs']:
        raise ValueError('std_ddof must be smaller than num_runs')
    if not 0 < settings['real_count'] <= len(dataset) or settings['fake_count'] <= 0:
        raise ValueError('Invalid real_count or fake_count')
    limit = min(settings['real_count'], settings['fake_count'])
    if not 2 <= settings['kid_subset_size'] <= limit:
        raise ValueError('kid_subset_size must be between 2 and min(real_count, fake_count)')
    if settings['kid_subsets'] <= 0 or not 1 <= settings['isc_splits'] <= settings['fake_count']:
        raise ValueError('Invalid kid_subsets or isc_splits')
    if not 1 <= settings['prc_neighborhood'] < limit:
        raise ValueError('prc_neighborhood must be smaller than both sample counts')
    prepared, pool_metadata = {}, {}
    for model in model_types:
        files, records = inspect_pool(pools[model], tuple(settings['image_size']))
        if len(files) < settings['fake_count']:
            raise ValueError(f'{model}: need {settings["fake_count"]} generated images, found {len(files)}')
        manifest_path = Path(pools[model]) / 'manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else None
        if manifest:
            if manifest.get('status') != 'complete':
                raise ValueError(f'{model}: sample manifest is not complete')
            if manifest.get('num_samples') != len(files) or manifest.get('generated_count') != len(files):
                raise ValueError(f'{model}: sample manifest count differs from files on disk')
            if manifest.get('model_type') != model:
                raise ValueError(f'{model}: sample manifest model_type mismatch')
            if metadata and manifest.get('dataset') != metadata['dataset']:
                raise ValueError(f'{model}: sample manifest dataset mismatch')
        prepared[model] = files
        pool_metadata[model] = {
            'directory': str(Path(pools[model]).resolve()), 'pool_count': len(files), 'files': records,
            'sampling_manifest': manifest,
            'provenance': 'manifest_present' if manifest else 'legacy_pool_training_provenance_unverified',
            'sampling_covers_entire_pool': len(files) == settings['fake_count'],
        }
        if len(files) == settings['fake_count']:
            print(f'{model}: every evaluation uses the full pool; no independent generated images are added.')
    output = create_fresh_directory(output)
    manifest = dict(metadata or {})
    manifest.update(status='running', settings=settings, pools=pool_metadata,
                    uncertainty='Repeated evaluation of fixed sample pools, not independent training',
                    std_definition=f'Across-run metric means; numpy.std(ddof={settings["std_ddof"]})',
                    environment=environment_info(), source_sha256=source_hashes())
    write_json(output / 'manifest.json', manifest)
    all_results = {model: [] for model in model_types}
    try:
        for run in range(settings['num_runs']):
            run_dir = output / f'run_{run + 1:02d}'
            real_indices = select_indices(len(dataset), settings['real_count'], settings['seed'], run, 0)
            real = save_images((dataset[index][0] for index in real_indices), run_dir / 'real')
            run_settings = dict(settings, metric_seed=(settings['metric_seed'] + run) % (2 ** 32))
            for model in model_types:
                # Keep each model's random stream stable when evaluating subsets.
                stream = MODEL_TYPES.index(model) + 1
                selected = select_indices(len(prepared[model]), settings['fake_count'], settings['seed'], run, stream)
                files = [prepared[model][index] for index in selected]
                fake = save_images(generated_images(files), run_dir / model)
                selection = {'run': run + 1, 'model': model, 'real_test_indices': real_indices,
                             'generated_files': [path.name for path in files], 'metric_seed': run_settings['metric_seed']}
                write_json(run_dir / f'{model}_selection.json', selection)
                print(f'Run {run + 1}/{settings["num_runs"]} {model}: real={len(real_indices)}, fake={len(files)}', flush=True)
                result = evaluate(real, fake, run_settings, metric_fn)
                all_results[model].append(result)
                write_json(run_dir / f'{model}_metrics.json', result)
                write_json(output / 'results_per_run.json', all_results)
        summaries = {model: summarize(values, settings['std_ddof']) for model, values in all_results.items()}
        improvements = {
            model: {m: improvement_percent(summaries['unet'][f'{m}_mean'], summaries[model][f'{m}_mean'],
                                           higher_is_better=m in ('IS', 'Precision', 'Recall')) for m in METRICS}
            for model in model_types if model != 'unet'
        } if 'unet' in summaries else {}
        write_json(output / 'summary.json', {'models': summaries, 'improvement_percent_vs_unet': improvements,
                                            'uncertainty': manifest['uncertainty'], 'std_definition': manifest['std_definition']})
        lines = ['Fixed sample pools; mean +/- across-evaluation std (NOT training-seed std).',
                 f'real={settings["real_count"]}, fake={settings["fake_count"]}, runs={settings["num_runs"]}, ddof={settings["std_ddof"]}']
        for model in model_types:
            lines.append(model + ': ' + ', '.join(f'{m}={summaries[model][m+"_mean"]:.6f} +/- {summaries[model][m+"_std"]:.6f}' for m in METRICS))
        (output / 'summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
        manifest['status'] = 'complete'
    except Exception as error:
        manifest.update(status='failed', error=str(error))
        raise
    finally:
        write_json(output / 'manifest.json', manifest)
    print(f'Saved evaluation: {output}', flush=True)
    return summaries


def main(args):
    config = load_config(args.config_path)
    name = dataset_name(config, args.dataset)
    defaults = dict(real_count=5000, fake_count=800, num_runs=5, seed=1234, metric_seed=2020,
                    kid_subset_size=500, kid_subsets=100, isc_splits=10, prc_neighborhood=3,
                    batch_size=32, std_ddof=0)
    settings = {key: getattr(args, key) if getattr(args, key) is not None else config.get('eval_params', {}).get(key, value)
                for key, value in defaults.items()}
    settings.update(cuda=args.cuda, image_size=[32, 32] if name == 'cifar10' else [28, 28])
    root = project_path(args.sample_root) if args.sample_root else BASE_DIR / name
    pools = {model: project_path(getattr(args, f'{model}_dir')) if getattr(args, f'{model}_dir') else root / f'samples_{model}_final'
             for model in args.models}
    run_id = safe_run_id(args.run_id or new_run_id())
    output = project_path(args.output_dir) if args.output_dir else BASE_DIR / 'evaluations' / name / run_id
    data_root = project_path(args.data_root or config['dataset_params']['im_path'])
    dataset = get_dataset(name, data_root, train=False)
    evaluate_experiment(dataset, pools, output, settings,
                        metadata={'dataset': name, 'run_id': run_id, 'data_root': str(data_root), 'config': config})


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', dest='config_path', default='config/default.yaml')
    parser.add_argument('--dataset', choices=['mnist', 'fashionmnist', 'fashion-mnist', 'cifar10', 'cifar'])
    parser.add_argument('--data_root')
    parser.add_argument('--sample_root', help='Parent of samples_<model>_final directories')
    parser.add_argument('--models', nargs='+', choices=MODEL_TYPES, default=list(LEGACY_MODEL_TYPES),
                        help='Models to evaluate; default preserves the original three-model protocol')
    for model in MODEL_TYPES:
        parser.add_argument(f'--{model}_dir', help=f'Override the {model} generated image directory')
    parser.add_argument('--output_dir', help='NEW evaluation directory; never overwrite a previous run')
    parser.add_argument('--run_id')
    parser.add_argument('--cuda', action='store_true')
    for key in ('real_count', 'fake_count', 'num_runs', 'seed', 'metric_seed', 'kid_subset_size',
                'kid_subsets', 'isc_splits', 'prc_neighborhood', 'batch_size', 'std_ddof'):
        parser.add_argument(f'--{key}', type=int)
    return parser


if __name__ == '__main__':
    main(make_parser().parse_args())
