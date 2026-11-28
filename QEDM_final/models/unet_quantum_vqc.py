import torch
import torch.nn.functional as F
from models.unet_base import Unet, get_time_embedding
from models.quantum_bottleneck import QuantumBottleneckVQC


class Unet_quantum(Unet):
    def __init__(self, model_config, use_gate=True, fusion_mode=None):
        super().__init__(model_config)

        self.fusion_mode = fusion_mode or ('time' if use_gate else 'nogate')
        self.use_gate = self.fusion_mode == 'time'

        bottleneck_channels = model_config['mid_channels'][-1]

        q_ratio = model_config.get('q_ratio', 0.5)

        self.quantum_bottleneck = QuantumBottleneckVQC(
            channels=bottleneck_channels,
            temb_dim=self.t_emb_dim,
            q_ratio=q_ratio,
            use_gate=use_gate,
            quantum_input_mode=model_config.get('quantum_input_mode', 'first4'),
            fusion_mode=self.fusion_mode,
        )

    def forward(self, x, t):

        out = self.conv_in(x)

        t_emb = self.t_proj(
            self._get_time_embedding(t)
        )

        down_outs = []

        for down in self.downs:
            down_outs.append(out)
            out = down(out, t_emb)

        for mid in self.mids:
            out = mid(out, t_emb)

        out = self.quantum_bottleneck(out, t_emb)

        for up in self.ups:
            down_out = down_outs.pop()
            out = up(out, down_out, t_emb)

        out = self.norm_out(out)
        out = F.silu(out)
        out = self.conv_out(out)

        return out

    def _get_time_embedding(self, t):
        return get_time_embedding(
            torch.as_tensor(t).long(),
            self.t_emb_dim
        )
