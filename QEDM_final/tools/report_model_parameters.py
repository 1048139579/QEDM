"""Report actual trainable counts for QEDM and its classical replacement."""
import argparse
import json
from pathlib import Path

from tools.experiment_utils import build_model, load_config, seed_model


def count(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def report(config_path):
    config = load_config(config_path)
    rows = []
    for name in ('quantum', 'classical_mlp_gate'):
        seed_model(config['train_params'].get('seed', 42))
        model = build_model(name, config['model_params'], 'cpu')
        block = model.quantum_bottleneck
        rows.append(dict(model=name, total_trainable=count(model),
                         bottleneck_trainable=count(block),
                         replacement_trainable=count(block.vqc),
                         shared_trainable=count(model)-count(block.vqc),
                         replacement_shapes={k: list(v.shape) for k, v in block.vqc.named_parameters()}))
    return {'config': config_path, 'models': rows}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='config/mnist_gate_ablation.yaml')
    parser.add_argument('--output', help='Optional NEW JSON output file')
    args = parser.parse_args()
    text = json.dumps(report(args.config), indent=2)
    print(text)
    if args.output:
        with Path(args.output).open('x', encoding='utf-8') as handle:
            handle.write(text + '\n')
