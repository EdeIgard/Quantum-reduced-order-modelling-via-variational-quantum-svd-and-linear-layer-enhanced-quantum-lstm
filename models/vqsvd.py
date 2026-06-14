import math
import os

import numpy as np
import pennylane as qml
import torch
import torch.nn as nn


class VQSVD(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.lr = config["lr"]
        self.module_type = config["module_type"]
        self.depth = config["depth"]
        self.epochs = config["epochs"]
        self.s_num = config["s_num"]
        self.device_name = config["device"]
        self.stable_time = config["stable_time"]
        self.data_dir = config["data_dir"]
        self.output_dir = config["output_dir"]
        self.weight_vec_type = config["weight_vec_type"]
        self.backend = config["backend"]
        self.n_qubits = config.get("n_qubits")
        self.wires = None
        self.matrix = None
        self.original_matrix = None
        self.length = None
        self.width = None
        self.matrix_size = None
        self.u_weights = None
        self.v_weights = None

    def setup(self):
        data = np.load(self.data_dir).T
        data = data[:, self.stable_time:]
        self.original_matrix = torch.tensor(data, dtype=torch.float32, device=self.device_name)
        self.length, self.width = self.original_matrix.shape

        inferred_qubits = int(math.ceil(math.log2(max(self.length, self.width))))
        self.n_qubits = inferred_qubits if self.n_qubits is None else self.n_qubits
        self.matrix_size = 2 ** self.n_qubits
        if self.matrix_size < max(self.length, self.width):
            raise ValueError("n_qubits is too small for the input matrix")

        self.wires = list(range(self.n_qubits))
        padded = torch.zeros((self.matrix_size, self.matrix_size), dtype=torch.complex64, device=self.device_name)
        padded[:self.length, :self.width] = self.original_matrix.to(torch.complex64)
        self.matrix = padded

        self.u_weights = nn.Parameter(0.01 * torch.randn(self.depth, self.n_qubits, device=self.device_name))
        self.v_weights = nn.Parameter(0.01 * torch.randn(self.depth, self.n_qubits, device=self.device_name))

        if self.weight_vec_type == "normal":
            self.weight_vec = torch.tensor([self.s_num - i for i in range(self.s_num)], dtype=torch.float32, device=self.device_name)
        else:
            self.weight_vec = torch.ones(self.s_num, dtype=torch.float32, device=self.device_name)

    def ansatz(self, weights, wires):
        for layer in range(self.depth):
            for i in range(self.n_qubits):
                qml.RY(weights[layer, i], wires=wires[i])
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[wires[i], wires[i + 1]])
            if self.n_qubits > 1:
                qml.CNOT(wires=[wires[-1], wires[0]])

    def unitary(self, weights):
        matrix_fn = qml.matrix(self.ansatz, wire_order=self.wires)
        matrix = matrix_fn(weights, self.wires)
        return matrix.to(self.device_name).to(torch.complex64)

    def forward(self):
        u_gate = self.unitary(self.u_weights)
        v_gate = self.unitary(self.v_weights)
        quantum_matrix = u_gate @ self.matrix @ v_gate
        diagonal = torch.real(torch.diag(quantum_matrix))
        self.diagonal = diagonal
        self.u_gate = u_gate
        self.v_gate = v_gate
        return -(self.weight_vec @ diagonal[:self.s_num])

    def training_step(self, save_parameters=True):
        if self.matrix is None:
            self.setup()

        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=10)

        for epoch in range(self.epochs):
            optimizer.zero_grad(set_to_none=True)
            loss = self.forward()
            loss.backward()
            optimizer.step()
            scheduler.step(loss.item())
            if (epoch + 1) % 10 == 0:
                print(f"[VQSVD] Epoch {epoch + 1}/{self.epochs}, Loss: {loss.item():.6f}, LR: {optimizer.param_groups[0]['lr']:.6f}")

        result = self.validation()
        if save_parameters:
            os.makedirs(self.output_dir, exist_ok=True)
            torch.save(self.state_dict(), os.path.join(self.output_dir, f"vqsvd_{self.module_type}.pth"))
            np.save(os.path.join(self.output_dir, f"time_series_{self.module_type}S{self.s_num}.npy"), result["time_series"])
            np.save(os.path.join(self.output_dir, f"U_{self.module_type}S{self.s_num}.npy"), result["U"])
        return result

    def validation(self):
        u_inverse = torch.linalg.inv(self.u_gate)
        v_inverse = torch.linalg.inv(self.v_gate)
        u_vec = u_inverse[:self.length, :self.s_num]
        vh_vec = v_inverse[:self.s_num, :self.width]
        singular_value_diag = torch.diag_embed(self.diagonal[:self.s_num].to(torch.complex64))
        approximate = u_vec @ singular_value_diag @ vh_vec
        time_series = singular_value_diag @ vh_vec
        error = torch.linalg.norm(approximate - self.original_matrix.to(torch.complex64))
        print(f"[VQSVD] Reconstruction error: {error.item():.6f}")
        return {
            "U": torch.real(u_vec).detach().cpu().numpy(),
            "time_series": torch.real(time_series).detach().cpu().numpy(),
            "singular_values": self.diagonal[:self.s_num].detach().cpu().numpy(),
            "reconstruction_error": float(error.item()),
        }
