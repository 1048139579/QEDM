"""Train the unchanged U-Net/VQC models with isolated, recorded experiments."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.experiment_utils import (
    BASE_DIR, MODEL_TYPES, build_model, create_fresh_directory, dataset_name,
    environment_info, generate_batches, get_dataset, load_config, new_run_id,
    project_path, resolve_device, safe_run_id, seed_model, sha256_file,
    source_hashes, validate_checkpoint, validate_image_config, write_json,
)


class NormalizeMinusOneToOne:
    def __call__(self, image):
        return image * 2 - 1


def save_preview(model, scheduler, config, output, epoch, device):
    import torch
    from torchvision.utils import make_grid
    from torchvision.transforms.functional import to_pil_image
    train_config = config['train_params']
    count = train_config['num_samples']
    batches = generate_batches(model, scheduler, config['model_params'], count, count,
                               device, train_config.get('preview_seed', 2026))
    # Exhaust the generator so RNG restoration happens before training continues.
    images = torch.cat([images for _, images in batches])
    folder = output / 'preview_samples'
    folder.mkdir(exist_ok=True)
    to_pil_image(make_grid(images, nrow=train_config['num_grid_rows'])).save(folder / f'epoch_{epoch:04d}.png')


def save_history_plots(history, output):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    epochs = [row['epoch'] for row in history]
    for key in ('loss', 'g'):
        selected = [(row['epoch'], row[key]) for row in history if row[key] is not None]
        if not selected:
            continue
        x, y = zip(*selected)
        np.save(output / f'{key}.npy', np.asarray(y))
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(x, y)
        ax.set(xlabel='Epoch', ylabel='Mean loss' if key == 'loss' else 'Mean gate value')
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(output / f'{key}.png', dpi=160)
        plt.close(fig)
    np.save(output / 'epochs.npy', np.asarray(epochs))


def train(args):
    import torch
    import torchvision.transforms as transforms
    from torch.utils.data import DataLoader, Subset
    from torch.optim import Adam
    from tqdm import tqdm
    from scheduler.linear_noise_scheduler import LinearNoiseScheduler

    config = load_config(args.config_path)
    name = dataset_name(config)
    validate_image_config(config, name)
    tc = config['train_params']
    seed = args.seed if args.seed is not None else tc.get('seed', 42)
    tc['seed'] = seed
    seed_values = {'model': seed, 'subset': tc.get('subset_seed', 42),
                   'loader': seed + 1, 'noise': seed + 2, 'timestep': seed + 3,
                   'preview': tc.get('preview_seed', 2026)}
    if any(value < 0 for value in seed_values.values()):
        raise ValueError('Seeds must be nonnegative')
    if min(tc['num_epochs'], tc['batch_size'], tc['num_samples'], tc['num_grid_rows']) <= 0 or tc['lr'] <= 0:
        raise ValueError('Training epochs, batch/sample counts, grid rows and lr must be positive')
    device = resolve_device(args.device)
    seed_model(seed)
    dataset = get_dataset(name, project_path(config['dataset_params']['im_path']), True,
                          transforms.Compose([transforms.ToTensor(), NormalizeMinusOneToOne()]))
    subset_size = config['dataset_params'].get('subset_size', 5000)
    subset_size = len(dataset) if subset_size is None else subset_size
    if not 0 < subset_size <= len(dataset):
        raise ValueError(f'subset_size must be between 1 and {len(dataset)}')
    generators = {key: torch.Generator().manual_seed(seed_values[key])
                  for key in ('subset', 'loader', 'noise', 'timestep')}
    indices = torch.randperm(len(dataset), generator=generators['subset'])[:subset_size].tolist()
    checkpoint = None
    resume_path = None
    if args.resume:
        resume_path = project_path(args.resume)
    elif args.resume_epoch:
        resume_path = BASE_DIR / tc['task_name'] / f'{args.model_type}_epoch_{args.resume_epoch}.pth'
    if resume_path:
        checkpoint = torch.load(resume_path, map_location='cpu', weights_only=True)
        validate_checkpoint(checkpoint, config, args.model_type, name)
        if 'optimizer_state_dict' not in checkpoint or 'epoch' not in checkpoint:
            raise ValueError('Resume requires a full training checkpoint, not raw final weights')
        if checkpoint.get('config'):
            saved = checkpoint['config']
            for key in ('batch_size', 'lr', 'seed', 'subset_seed'):
                if saved['train_params'].get(key) != tc.get(key):
                    raise ValueError(f'Resume {key} differs; use the original configuration')
            if saved['dataset_params'] != config['dataset_params']:
                raise ValueError('Resume dataset configuration differs')
        if 'subset_indices' in checkpoint:
            indices = checkpoint['subset_indices']
            if len(indices) != subset_size or len(set(indices)) != len(indices) or not all(0 <= i < len(dataset) for i in indices):
                raise ValueError('Checkpoint subset is incompatible with this dataset')
    start_epoch = checkpoint['epoch'] if checkpoint else 0
    if not 0 <= start_epoch < tc['num_epochs']:
        raise ValueError('num_epochs must exceed the checkpoint epoch')
    model = build_model(args.model_type, config['model_params'], device)
    optimizer = Adam(model.parameters(), lr=tc['lr'])
    history = []
    if checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        history = checkpoint.get('history', [])
        if 'rng_states' in checkpoint:
            state = checkpoint['rng_states']
            for key in ('loader', 'noise', 'timestep'):
                generators[key].set_state(state[key].cpu())
            torch.set_rng_state(state['torch_cpu'].cpu())
            if device.type == 'cuda':
                if len(state['torch_cuda']) != torch.cuda.device_count():
                    raise ValueError('Exact resume requires the same CUDA device count')
                torch.cuda.set_rng_state_all([s.cpu() for s in state['torch_cuda']])
        else:
            print('Legacy checkpoint: optimizer/model restored, but exact RNG continuation cannot be recovered.')
    loader = DataLoader(Subset(dataset, indices), batch_size=tc['batch_size'], shuffle=True,
                        generator=generators['loader'], num_workers=0, pin_memory=device.type == 'cuda')
    scheduler = LinearNoiseScheduler(**config['diffusion_params'])
    criterion = torch.nn.MSELoss()
    run_id = safe_run_id(args.run_id or new_run_id())
    root = project_path(args.output_dir) if args.output_dir else BASE_DIR / 'experiments'
    output = create_fresh_directory(root / name / run_id / args.model_type)
    metadata = {
        'status': 'running', 'dataset': name, 'model_type': args.model_type, 'run_id': run_id,
        'config': config, 'seeds': seed_values, 'device': str(device),
        'environment': environment_info(), 'source_sha256': source_hashes(),
        'resume_checkpoint': str(resume_path) if resume_path else None,
        'resume_sha256': sha256_file(resume_path) if resume_path else None,
        'resume_rng_restored': bool(checkpoint and 'rng_states' in checkpoint),
        'training_count': len(indices), 'start_epoch': start_epoch,
        'loss_and_gate_average': 'sample-weighted mean across an epoch',
        'registered_trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'preview_policy': 'same initial and ancestral noise at every preview epoch; isolated RNG',
    }
    write_json(output / 'manifest.json', metadata)
    write_json(output / 'subset_indices.json', indices)
    print(f'Device: {device}; output: {output}', flush=True)
    model.train()
    try:
        for epoch in range(start_epoch, tc['num_epochs']):
            loss_sum, gate_sum, seen, gate_seen = 0.0, 0.0, 0, 0
            for image, _ in tqdm(loader, desc=f'Epoch {epoch + 1}'):
                image = image.float().to(device)
                # CPU generators are separate from initialization and preview sampling.
                noise = torch.randn(image.shape, generator=generators['noise']).to(device)
                t = torch.randint(0, scheduler.num_timesteps, (image.shape[0],),
                                  generator=generators['timestep']).to(device)
                optimizer.zero_grad(set_to_none=True)
                prediction = model(scheduler.add_noise(image, noise, t), t)
                loss = criterion(prediction, noise)
                loss.backward()
                optimizer.step()
                count = image.shape[0]
                loss_sum += loss.item() * count
                seen += count
                bottleneck = getattr(model, 'quantum_bottleneck', None)
                if bottleneck is not None and hasattr(bottleneck, 'last_g'):
                    gate_sum += float(bottleneck.last_g) * count
                    gate_seen += count
            row = {'epoch': epoch + 1, 'loss': loss_sum / seen,
                   'g': gate_sum / gate_seen if gate_seen else None}
            history.append(row)
            write_json(output / 'history.json', history)
            # JSONL retains an easy-to-parse log; each new run has its own file.
            import json
            with (output / 'log.jsonl').open('a', encoding='utf-8') as handle:
                handle.write(json.dumps(row) + '\n')
            rng_states = {key: generators[key].get_state() for key in ('loader', 'noise', 'timestep')}
            rng_states.update(torch_cpu=torch.get_rng_state(),
                              torch_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
            saved = {'epoch': epoch + 1, 'model_state_dict': model.state_dict(),
                     'optimizer_state_dict': optimizer.state_dict(), 'config': config,
                     'dataset': name, 'model_type': args.model_type, 'subset_indices': indices,
                     'history': history, 'rng_states': rng_states}
            checkpoint_path = output / f'{args.model_type}_epoch_{epoch + 1}.pth'
            torch.save(saved, checkpoint_path)
            if (epoch + 1) % 5 == 0:
                save_preview(model, scheduler, config, output, epoch + 1, device)
            print(row, flush=True)
        # Full checkpoint includes provenance and can be used for sampling or resume.
        final_path = output / f'ddpm_{args.model_type}.pth'
        torch.save(saved, final_path)
        save_history_plots(history, output)
        metadata.update(status='complete', final_checkpoint=str(final_path),
                        final_checkpoint_sha256=sha256_file(final_path), final_epoch=tc['num_epochs'])
    except Exception as error:
        metadata.update(status='failed', error=str(error))
        raise
    finally:
        write_json(output / 'manifest.json', metadata)
    print(f'Training complete: {output}', flush=True)
    return output


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', dest='config_path', default='config/default.yaml')
    parser.add_argument('--model_type', choices=MODEL_TYPES, default='unet')
    parser.add_argument('--run_id', help='Shared experiment name; models get separate child directories')
    parser.add_argument('--output_dir', help='Experiments root, default <project>/experiments')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--device', default='auto')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--resume', help='Full checkpoint path; continuation is written to a NEW run')
    group.add_argument('--resume_epoch', type=int, default=0, help='Legacy checkpoint from task_name directory')
    return parser


if __name__ == '__main__':
    train(make_parser().parse_args())
