import argparse
import json
from tools.experiment_utils import build_model, load_config, seed_model


def count(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Actual trainable counts; no training required')
    parser.add_argument('--config', default='config/mnist_gate_ablation.yaml')
    args = parser.parse_args()
    cfg = load_config(args.config)
    rows = []
    for name in ('quantum', 'quantum_nogate', 'classical_mlp_gate', 'classical_mlp_nogate'):
        seed_model(cfg['train_params'].get('seed', 42))
        model = build_model(name, cfg['model_params'], 'cpu')
        block = model.quantum_bottleneck
        rows.append(dict(model=name, total=count(model), replacement=count(block.vqc),
                         fusion_gate=count(block.gate) if hasattr(block, 'gate') else 0))
    print(json.dumps(rows, indent=2))
