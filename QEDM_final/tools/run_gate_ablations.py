"""Run the fixed-gate ablation on both datasets; use --dry_run to inspect commands."""
import argparse
import subprocess
import sys

from tools.experiment_utils import BASE_DIR, MODEL_TYPES, safe_run_id

NEW_MODELS = ('quantum_fixedgate',)


def commands(args):
    safe_run_id(args.run_id)
    for dataset in args.datasets:
        config = f'config/{dataset}_gate_ablation.yaml'
        root = BASE_DIR / 'experiments' / dataset / args.run_id
        samples = root / 'samples'
        for model in NEW_MODELS:
            if args.stage in ('all', 'train'):
                yield [sys.executable, '-m', 'tools.train_ddpm', '--config', config,
                       '--model_type', model, '--run_id', args.run_id,
                       '--device', args.device]
            if args.stage in ('all', 'sample'):
                yield [sys.executable, '-m', 'tools.sample_ddpm', '--config', config,
                       '--model_type', model, '--checkpoint', str(root / model / f'ddpm_{model}.pth'),
                       '--output_dir', str(samples), '--run_id', args.run_id,
                       '--device', args.device]
        if args.stage in ('all', 'evaluate'):
            command = [sys.executable, '-m', 'tools.eval_ddpm_metrics', '--config', config,
                       '--models', *MODEL_TYPES, '--sample_root', str(BASE_DIR / dataset),
                       '--output_dir', str(root / 'evaluation')]
            for model in NEW_MODELS:
                command.extend([f'--{model}_dir', str(samples / f'samples_{model}_final')])
            if args.cuda_metrics:
                command.append('--cuda')
            yield command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run_id', required=True)
    parser.add_argument('--datasets', nargs='+', choices=['mnist', 'fashionmnist'],
                        default=['mnist', 'fashionmnist'])
    parser.add_argument('--stage', choices=['all', 'train', 'sample', 'evaluate'], default='all')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--cuda_metrics', action='store_true')
    parser.add_argument('--dry_run', action='store_true')
    args = parser.parse_args()
    for command in commands(args):
        print(subprocess.list2cmdline(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=BASE_DIR, check=True)


if __name__ == '__main__':
    main()
