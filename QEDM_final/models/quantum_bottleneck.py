import torch
import torch.nn as nn
from models.vqc_layer import N_QUBITS, VQCLayer


class QuantumGate(nn.Module):
    def __init__(self, temb_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(temb_dim, temb_dim),
            nn.SiLU(),
            nn.Linear(temb_dim, 1)
        )

        nn.init.constant_(self.net[-1].bias, -0.5)

    def forward(self, t_emb):
        return torch.sigmoid(self.net(t_emb))


class QuantumBottleneckVQC(nn.Module):
    def __init__(self, channels, temb_dim, q_ratio=0.25, use_gate=True,
                 quantum_input_mode="first4", fusion_mode=None):
        super().__init__()

        self.fusion_mode = fusion_mode or ('time' if use_gate else 'nogate')
        if self.fusion_mode not in ('time', 'fixed', 'nogate'):
            raise ValueError('fusion_mode must be time, fixed, or nogate')
        self.use_gate = self.fusion_mode == 'time'
        if quantum_input_mode not in ("first4", "projected"):
            raise ValueError("quantum_input_mode must be 'first4' or 'projected'")
        self.quantum_input_mode = quantum_input_mode

        self.q_channels = int(channels * q_ratio)
        self.rest_channels = channels - self.q_channels
        if self.q_channels < N_QUBITS or self.rest_channels < 0:
            raise ValueError(
                "q_ratio must select between "
                f"{N_QUBITS} and {channels} quantum channels; "
                f"got q_ratio={q_ratio} ({self.q_channels} channels)"
            )

        self.vqc = VQCLayer()
        self.fc = nn.Linear(N_QUBITS, self.q_channels)
        self.fuse = nn.Conv2d(channels, channels, 1)

        if self.use_gate:
            self.gate = QuantumGate(temb_dim)
        elif self.fusion_mode == 'fixed':
            # Persistent marker prevents raw NoGate weights loading as FixedGate.
            self.register_buffer('fixed_gate', torch.tensor(0.5))

        # Keep legacy parameter names and initialization order unchanged.
        # A separate config opts into the new architecture; old weights remain
        # strictly loadable with first4, but cannot silently initialize projected.
        if quantum_input_mode == "projected":
            self.input_projection = nn.Linear(self.q_channels, N_QUBITS)

    def forward(self, x, t_emb):

        if x.ndim != 4 or x.shape[1] != self.q_channels + self.rest_channels:
            raise ValueError(
                "QuantumBottleneckVQC received an incompatible feature map: "
                f"expected [B, {self.q_channels + self.rest_channels}, H, W], "
                f"got {tuple(x.shape)}"
            )

        q = x[:, :self.q_channels]
        rest = x[:, self.q_channels:]

        if self.quantum_input_mode == "projected":
            # Every carrier channel contributes to four learned circuit angles.
            # No angle clipping/scaling: test that as a separate ablation.
            angles = self.input_projection(q.mean(dim=(2, 3)))
            q_feat = self.vqc(angles[:, :, None, None])
        else:
            q_feat = self.vqc(q)
        q_feat = self.fc(q_feat)

        q_feat = q_feat[:, :, None, None].expand_as(q)

        out = torch.cat([q_feat, rest], dim=1)
        out = self.fuse(out)

        if self.fusion_mode != 'nogate':
            if self.fusion_mode == 'time':
                g = self.gate(t_emb)
            else:
                g = self.fixed_gate.expand(x.shape[0], 1)

            # Keep diagnostics detached from autograd.  In particular, do not
            # call .item() here: that synchronizes the accelerator every step.
            self.last_g = g.detach().mean()

            # Keep the per-sample diagnostic on its current device as well.
            # Callers that need NumPy/plotting data can transfer it explicitly.
            self.last_g_vector = g.detach().view(g.shape[0])

            out = x + g.view(-1, 1, 1, 1) * (out - x)

        else:
            out = out + x

        return out
