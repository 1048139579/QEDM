import torch
import torch.nn as nn
import pennylane as qml

# The circuit shape is part of the checkpoint/model contract.
N_QUBITS = 4
N_LAYERS = 2

dev = qml.device("default.qubit", wires=N_QUBITS)


@qml.qnode(dev, interface="torch")
def circuit(inputs, weights):
    """
    inputs: [N_QUBITS] or [batch, N_QUBITS]
    weights: [N_LAYERS, N_QUBITS]

    Indexing the last axis lets PennyLane broadcast a complete batch through
    one QNode execution.  A one-dimensional input keeps the old behaviour.
    """
    for i in range(N_QUBITS):
        qml.RY(inputs[..., i], wires=i)

    for l in range(N_LAYERS):
        for i in range(N_QUBITS):
            qml.RY(weights[l, i], wires=i)

        for i in range(N_QUBITS - 1):
            qml.CNOT(wires=[i, i + 1])

    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]


class VQCLayer(nn.Module):
    def __init__(self):
        super().__init__()

        self.weights = nn.Parameter(
            0.01 * torch.randn(N_LAYERS, N_QUBITS)
        )

    def forward(self, x):
        """
        x: [B, C, H, W]
        return: [B, N_QUBITS]
        """

        if x.ndim != 4:
            raise ValueError(f"VQCLayer expects [B, C, H, W], got {tuple(x.shape)}")
        if x.shape[1] < N_QUBITS:
            raise ValueError(
                f"VQCLayer needs at least {N_QUBITS} channels, got {x.shape[1]}"
            )

        # Only these channels were ever consumed by the circuit.  Slicing
        # before pooling avoids reducing all remaining quantum-branch channels.
        encoded = x[:, :N_QUBITS].mean(dim=(2, 3))

        # PennyLane parameter broadcasting replaces one QNode call per sample
        # with one batched execution. Each measurement has shape [B].
        measured = circuit(encoded, self.weights)
        return torch.stack(measured, dim=-1).to(dtype=x.dtype)
