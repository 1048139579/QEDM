"""Shared experiment bookkeeping; importing this module does not require Torch."""
import hashlib
import importlib.metadata
import json
import platform
import re
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

BASE_DIR = Path(__file__).resolve().parents[1]
LEGACY_MODEL_TYPES = ('unet', 'quantum', 'quantum_nogate')
MODEL_TYPES = LEGACY_MODEL_TYPES + ('quantum_fixedgate', 'classical_mlp_gate')
MODEL_TYPES = MODEL_TYPES + ('classical_mlp_nogate',)


def project_path(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else BASE_DIR / path).resolve()


def load_config(path):
    import yaml
    with project_path(path).open(encoding='utf-8') as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError('Config must be a YAML mapping')
    return config


def dataset_name(config, override=None):
    name = override or config.get('dataset_params', {}).get('name')
    if name is None:
        name = config.get('train_params', {}).get('task_name')
    aliases = {'fashion-mnist': 'fashionmnist', 'cifar': 'cifar10'}
    name = aliases.get(str(name).lower(), str(name).lower())
    if name not in ('mnist', 'fashionmnist', 'cifar10'):
        raise ValueError('Set dataset_params.name to mnist, fashionmnist, or cifar10')
    return name


def validate_image_config(config, dataset):
    expected = (3, 32) if dataset == 'cifar10' else (1, 28)
    actual = (config['model_params']['im_channels'], config['model_params']['im_size'])
    if actual != expected:
        raise ValueError(f'{dataset} requires (im_channels, im_size)={expected}; got {actual}')


def new_run_id():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:8]


def safe_run_id(value):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', value):
        raise ValueError('run_id must contain only letters, numbers, _, - or .')
    return value


def create_fresh_directory(path):
    """Never silently reuse an experiment directory or mix old outputs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.mkdir(exist_ok=False)
    return path


def write_json(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def environment_info():
    versions = {}
    for package in ('torch', 'torchvision', 'PennyLane', 'numpy', 'Pillow', 'PyYAML', 'torch-fidelity'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {'python': platform.python_version(), 'platform': platform.platform(), 'packages': versions}


def source_hashes():
    files = [*BASE_DIR.joinpath('models').glob('*.py'),
             BASE_DIR / 'scheduler/linear_noise_scheduler.py',
             *BASE_DIR.joinpath('tools').glob('*.py')]
    return {str(p.relative_to(BASE_DIR)): sha256_file(p) for p in sorted(files)}


def batch_ranges(total, batch_size):
    if total <= 0 or batch_size <= 0:
        raise ValueError('num_samples and batch_size must be positive')
    for start in range(0, total, batch_size):
        yield start, min(batch_size, total - start)


def resolve_device(requested):
    import torch
    name = ('cuda' if torch.cuda.is_available() else 'cpu') if requested == 'auto' else requested
    device = torch.device(name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA was requested but is unavailable')
    if device.type not in ('cpu', 'cuda'):
        raise ValueError('Only cpu and cuda devices are supported')
    return device


def seed_model(seed):
    import random
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def build_model(model_type, config, device):
    if model_type == 'classical_mlp_nogate':
        from models.unet_classical_mlp_nogate import UnetClassicalMLPNoGate
        return UnetClassicalMLPNoGate(config).to(device)
    from models.unet_base import Unet
    if model_type == 'unet':
        return Unet(config).to(device)
    if model_type == 'classical_mlp_gate':
        from models.unet_classical_mlp import UnetClassicalMLPGate
        return UnetClassicalMLPGate(config).to(device)
    from models.unet_quantum_vqc import Unet_quantum
    if model_type not in MODEL_TYPES:
        raise ValueError(f'Unknown model type: {model_type}')
    mode = {'quantum': 'time', 'quantum_nogate': 'nogate',
            'quantum_fixedgate': 'fixed'}[model_type]
    return Unet_quantum(config, fusion_mode=mode).to(device)


def get_dataset(name, root, train, transform=None):
    from torchvision.datasets import MNIST, FashionMNIST, CIFAR10
    cls = {'mnist': MNIST, 'fashionmnist': FashionMNIST, 'cifar10': CIFAR10}[name]
    return cls(root=str(root), train=train, download=True, transform=transform)


def validate_checkpoint(checkpoint, config, model_type, dataset):
    if not isinstance(checkpoint, dict):
        raise ValueError('Checkpoint must be a state_dict or a training checkpoint')
    if 'model_state_dict' not in checkpoint:
        return  # Legacy raw state_dict: strict loading still checks tensor shapes.
    if checkpoint.get('model_type', model_type) != model_type:
        raise ValueError('Checkpoint model_type mismatch')
    if checkpoint.get('dataset', dataset) != dataset:
        raise ValueError('Checkpoint dataset mismatch')
    if checkpoint.get('config'):
        for section in ('model_params', 'diffusion_params'):
            if checkpoint['config'][section] != config[section]:
                raise ValueError(f'Checkpoint {section} differs from config')


def generate_batches(model, scheduler, model_config, total, batch_size, device, seed):
    """Isolate ancestral sampling RNG, including scheduler.randn_like.

    Same seed/config/batch size pairs sampling noise across models/epochs.
    Restores the caller's Torch RNG after iteration or generator.close().
    """
    import torch
    cuda_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    was_training = model.training
    try:
        model.eval()
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(seed)
            if cuda_devices:
                torch.cuda.manual_seed_all(seed)
            with torch.no_grad():
                for start, count in batch_ranges(total, batch_size):
                    x = torch.randn(count, model_config['im_channels'],
                                    model_config['im_size'], model_config['im_size'], device=device)
                    for step in reversed(range(scheduler.num_timesteps)):
                        t = torch.full((count,), step, dtype=torch.long, device=device)
                        x, _ = scheduler.sample_prev_timestep(x, model(x, t), t)
                    yield start, (x.clamp(-1, 1).cpu() + 1) / 2
    finally:
        model.train(was_training)
