"""Classical-Fusion control: the existing MLP branch with additive fusion."""
from models.unet_classical_mlp import UnetClassicalMLPGate


class UnetClassicalMLPNoGate(UnetClassicalMLPGate):
    """Retain first4/GAP/MLP/mapping/fusion, replace time gate with F + F_fuse.

    Construct the existing MLP-Gate model first so a paired initialization seed
    gives identical retained parameters. Delete the gate instead of retaining
    unused trainable parameters. U-Net time conditioning remains active.
    """

    def __init__(self, model_config):
        super().__init__(model_config)
        block = self.quantum_bottleneck
        if block.fusion_mode != 'time' or not hasattr(block, 'gate'):
            raise ValueError('Expected the previously supplied Classical-MLP-Gate implementation')
        del block.gate
        self.fusion_mode = block.fusion_mode = 'nogate'
        self.use_gate = block.use_gate = False
