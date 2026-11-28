"""Run from this file's project root; preserve existing model order and code."""
import ast
from pathlib import Path

MODEL = 'classical_mlp_nogate'
REGISTER = "MODEL_TYPES = MODEL_TYPES + ('classical_mlp_nogate',)"
FACTORY = [
    "    if model_type == 'classical_mlp_nogate':\n",
    "        from models.unet_classical_mlp_nogate import UnetClassicalMLPNoGate\n",
    "        return UnetClassicalMLPNoGate(config).to(device)\n",
]


def patched_source(source):
    tree = ast.parse(source)
    assignments = [n for n in tree.body if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == 'MODEL_TYPES' for t in n.targets)]
    factories = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'build_model']
    if not assignments or len(factories) != 1:
        raise ValueError('Cannot locate MODEL_TYPES/build_model; no files changed')
    factory = factories[0]
    if [a.arg for a in factory.args.args] != ['model_type', 'config', 'device']:
        raise ValueError('Unexpected build_model signature; no files changed')
    if not any(isinstance(n, ast.Constant) and n.value == 'classical_mlp_gate' for n in ast.walk(factory)):
        raise ValueError('Install the earlier Classical-MLP-Gate patch first')
    registered = any(isinstance(n, ast.Constant) and n.value == MODEL
                     for a in assignments for n in ast.walk(a.value))
    integrated = any(isinstance(n, ast.Constant) and n.value == MODEL for n in ast.walk(factory))
    if registered or integrated:
        if registered and integrated and REGISTER in source and ''.join(FACTORY) in source:
            return source
        raise ValueError('Existing/partial NoGate registration detected; no files changed')
    lines = source.splitlines(keepends=True)
    if lines and not lines[-1].endswith('\n'):
        lines[-1] += '\n'
    first = factory.body[0]
    is_doc = isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str)
    insertion = first.end_lineno if is_doc else first.lineno - 1
    edits = [(assignments[-1].end_lineno, [REGISTER + '\n']), (insertion, FACTORY)]
    for index, additions in sorted(edits, reverse=True):
        lines[index:index] = additions
    result = ''.join(lines)
    ast.parse(result)
    return result


def main():
    root = Path(__file__).resolve().parent
    for rel in ('models/unet_classical_mlp.py', 'models/unet_classical_mlp_nogate.py'):
        if not (root / rel).is_file():
            raise SystemExit('Missing required file: ' + rel)
    target = root / 'tools/experiment_utils.py'
    original = target.read_bytes()
    source = original.decode('utf-8-sig')
    result = patched_source(source)
    if result == source:
        print('Already installed; nothing changed.')
        return
    backup = target.with_name('experiment_utils.py.before_classical_nogate.bak')
    with backup.open('xb') as handle:
        handle.write(original)
    temporary = target.with_name('experiment_utils.py.nogate.tmp')
    with temporary.open('x', encoding='utf-8', newline='') as handle:
        handle.write(result)
    temporary.replace(target)
    print('Installed classical_mlp_nogate; original model order preserved.')
    print('Backup:', backup)


if __name__ == '__main__':
    main()
