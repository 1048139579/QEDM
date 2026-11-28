"""Parameter-matched classical replacement for the first4 VQC branch."""
import torch
from torch import nn

from models.unet_quantum_vqc import Unet_quantum


class ClassicalMLP4(nn.Module):
    """First four channels -> GAP -> Linear(4, 1) -> SiLU -> Linear(1, 4).

    Both linear layers are bias-free: 4 * 1 + 1 * 4 = 8 parameters,
    matching the four-qubit, two-layer VQC's eight rotation angles.
    The narrow hidden layer is an explicit parameter-budget constraint.
    """

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 1, bias=False),
            nn.SiLU(),
            nn.Linear(1, 4, bias=False),
        )

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] < 4:
            raise ValueError('ClassicalMLP4 expects [B, C, H, W] with C >= 4')
        encoded = x[:, :4].mean(dim=(2, 3))
        return self.net(encoded)


class UnetClassicalMLPGate(Unet_quantum):
    """Keep QEDM's backbone, output mapping and time gate; replace only VQC.

    Constructing the common network first preserves its initialization for a
    paired seed. Replacement initialization uses an isolated CPU RNG context,
    leaving the caller's RNG stream identical to QEDM construction. The removed
    VQC is not registered in the final model and no quantum circuit is executed
    in this model's forward pass.
    """

    def __init__(self, model_config):
        if model_config.get('quantum_input_mode', 'first4') != 'first4':
            raise ValueError('Classical-MLP-Gate requires first4, not projected encoding')
        super().__init__(model_config, fusion_mode='time')
        with torch.random.fork_rng(devices=[]):
            replacement = ClassicalMLP4()
        # Keep the common bottleneck forward implementation completely intact.
        # Different state_dict keys reject cross-loading VQC and MLP weights.
        self.quantum_bottleneck.vqc = replacement
