"""Reproducible, streamed DDPM sampling with checkpoint provenance."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.experiment_utils import (
    BASE_DIR, MODEL_TYPES, build_model, create_fresh_directory, dataset_name,
    environment_info, generate_batches, load_config, new_run_id, project_path,
    resolve_device, safe_run_id, seed_model, sha256_file, source_hashes,
    validate_checkpoint, validate_image_config, write_json,
)


def infer(args):
    import torch
    from torchvision.transforms.functional import to_pil_image
    from scheduler.linear_noise_scheduler import LinearNoiseScheduler

    config = load_config(args.config_path)
    dataset = dataset_name(config)
    validate_image_config(config, dataset)
    params = config.get('sample_params', {})
    total = args.num_samples if args.num_samples is not None else params.get('num_samples', 1000)
    batch_size = args.batch_size if args.batch_size is not None else params.get('batch_size', 8)
    seed = args.seed if args.seed is not None else params.get('seed', 2026)
    if total <= 0 or batch_size <= 0 or seed < 0:
        raise ValueError('Sample counts must be positive and seed nonnegative')
    device = resolve_device(args.device)
    ckpt_path = project_path(args.checkpoint) if args.checkpoint else (
        BASE_DIR / config['train_params']['task_name'] / f'ddpm_{args.model_type}.pth')
    if not ckpt_path.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {ckpt_path}; supply --checkpoint')
    checkpoint_hash = sha256_file(ckpt_path)
    checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    validate_checkpoint(checkpoint, config, args.model_type, dataset)
    seed_model(seed)
    model = build_model(args.model_type, config['model_params'], device)
    model.load_state_dict(checkpoint.get('model_state_dict', checkpoint), strict=True)
    scheduler = LinearNoiseScheduler(**config['diffusion_params'])
    run_id = safe_run_id(args.run_id or new_run_id())
    root = project_path(args.output_dir) if args.output_dir else BASE_DIR / 'experiments' / dataset / 'sampling' / run_id
    sample_dir = create_fresh_directory(root / f'samples_{args.model_type}_final')
    manifest = {
        'status': 'running', 'run_id': run_id, 'dataset': dataset, 'model_type': args.model_type,
        'checkpoint': str(ckpt_path), 'checkpoint_sha256': checkpoint_hash,
        'checkpoint_epoch': checkpoint.get('epoch'),
        'checkpoint_metadata_verified': 'config' in checkpoint,
        'config': config, 'num_samples': total, 'batch_size': batch_size, 'seed': seed,
        'device': str(device), 'environment': environment_info(), 'source_sha256': source_hashes(),
        'generated_count': 0,
    }
    write_json(sample_dir / 'manifest.json', manifest)
    print(f'Saving {total} images to {sample_dir}', flush=True)
    if not manifest['checkpoint_metadata_verified']:
        print('Legacy checkpoint: dataset/training provenance cannot be verified from metadata.')
    try:
        for start, images in generate_batches(model, scheduler, config['model_params'], total, batch_size, device, seed):
            for offset, img in enumerate(images):
                to_pil_image(img).save(sample_dir / f'{start + offset:06d}.png')
            manifest['generated_count'] = start + len(images)
            write_json(sample_dir / 'manifest.json', manifest)
            print(f'{manifest["generated_count"]}/{total}', flush=True)
        manifest['status'] = 'complete'
    except Exception as error:
        manifest.update(status='failed', error=str(error))
        raise
    finally:
        write_json(sample_dir / 'manifest.json', manifest)
    return sample_dir


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', dest='config_path', default='config/default.yaml')
    parser.add_argument('--model_type', choices=MODEL_TYPES, default='unet')
    parser.add_argument('--checkpoint', help='Raw state_dict or full training checkpoint')
    parser.add_argument('--output_dir', help='Parent of a NEW samples_<model_type>_final directory')
    parser.add_argument('--run_id')
    parser.add_argument('--num_samples', type=int)
    parser.add_argument('--batch_size', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--device', default='cpu', help='cpu, cuda, cuda:0, or auto')
    return parser


if __name__ == '__main__':
    infer(make_parser().parse_args())
