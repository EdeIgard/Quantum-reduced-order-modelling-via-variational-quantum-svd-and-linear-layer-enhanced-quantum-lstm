import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data_utils import TimeSeriesDataset


class LQLSTM(nn.Module):
    def __init__(self, config, counter=-1):
        super().__init__()
        self.config = config
        self.device_name = config["accelerator"]
        self.lr = config["lr"]
        self.n_qubits = config["n_qubits"]
        self.input_dim = config["input_dim"]
        self.hidden_dim = config["hidden_dim"]
        self.depth = config["depth"]
        self.backend = config["backend"]
        self.batch_size = config["batch_size"]
        self.n_timestep = config["seq_length"]
        self.batch_first = config["batch_first"]
        self.dropout_rate = config["dropout"]
        self.module_type = config["module_type"]
        self.concat_size = self.input_dim + self.hidden_dim

        self.train_set = TimeSeriesDataset("train", config)
        self.val_set = TimeSeriesDataset("val", config)
        self.test_set = TimeSeriesDataset("test", config)

        suffix = "" if counter == -1 else f"_{counter}"
        self.parameter_dir = f"{config['parameter_dir']}/lqlstm_{self.module_type}Q{self.n_qubits}H{self.hidden_dim}{suffix}.pth"

        self.setup()
        self.to(self.device_name)

    def setup(self):
        part_names = ["forget", "input", "update", "output"]
        self.wires_list = [[f"wire_{part}_{i}" for i in range(self.n_qubits)] for part in part_names]
        self.devs = [qml.device(self.backend, wires=wires) for wires in self.wires_list]

        self.vqc_forget = self.vqc_setup(self.devs[0], self.wires_list[0])
        self.vqc_input = self.vqc_setup(self.devs[1], self.wires_list[1])
        self.vqc_update = self.vqc_setup(self.devs[2], self.wires_list[2])
        self.vqc_output = self.vqc_setup(self.devs[3], self.wires_list[3])

        self.clayer_in = nn.Linear(self.concat_size, self.n_qubits)
        self.clayer_out_forget = nn.Linear(self.n_qubits, self.hidden_dim)
        self.clayer_out_input = nn.Linear(self.n_qubits, self.hidden_dim)
        self.clayer_out_update = nn.Linear(self.n_qubits, self.hidden_dim)
        self.clayer_out_output = nn.Linear(self.n_qubits, self.hidden_dim)
        self.dropout = nn.Dropout(self.dropout_rate)
        self.final = nn.Linear(self.hidden_dim, self.input_dim)

    def training_step(self, num_epochs=30, save_parameters=True, patience=5):
        self.train()
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        pin = next(self.parameters()).device.type == "cuda"
        dataloader = DataLoader(self.train_set, batch_size=self.batch_size, shuffle=True, pin_memory=pin)
        best_val_loss = float("inf")
        patience_counter = 0

        for epoch in range(num_epochs):
            total_loss = 0.0
            for x_data, y_data in dataloader:
                device = next(self.parameters()).device
                x_data = x_data.to(device, non_blocking=pin)
                y_data = y_data.to(device, non_blocking=pin)
                optimizer.zero_grad(set_to_none=True)
                pred = self.forward(x_data).flatten()
                loss = F.mse_loss(pred, y_data.flatten())
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            avg_loss = total_loss / len(dataloader)
            val_loss = self.validation_step()
            print(f"[LQLSTM] Epoch {epoch + 1}/{num_epochs}, Avg Loss: {avg_loss:.6f}, Val Loss: {val_loss:.6f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                if save_parameters:
                    torch.save(self.state_dict(), self.parameter_dir)
            else:
                patience_counter += 1
                print(f"No improvement. Patience: {patience_counter}/{patience}")
                if patience_counter >= patience:
                    print(f"Early stopping triggered at epoch {epoch + 1}")
                    break

    @torch.no_grad()
    def validation_step(self):
        self.eval()
        pin = next(self.parameters()).device.type == "cuda"
        val_loader = DataLoader(self.val_set, batch_size=self.batch_size, shuffle=False, pin_memory=pin)
        total_se = 0.0
        total_n = 0

        for x_data, y_data in val_loader:
            device = next(self.parameters()).device
            x_data = x_data.to(device, non_blocking=pin)
            y_data = y_data.to(device, non_blocking=pin)
            pred = self.forward(x_data).view_as(y_data)
            total_se += F.mse_loss(pred, y_data, reduction="sum").item()
            total_n += y_data.numel()

        self.train()
        return total_se / max(total_n, 1)

    @torch.no_grad()
    def predictor(self, init_history, steps=1):
        self.eval()
        device = next(self.parameters()).device
        seq_len = self.n_timestep
        input_dim = self.input_dim

        x_min = torch.tensor(self.train_set.x_min, dtype=torch.float32, device=device).reshape(1, 1, -1)
        x_den = torch.tensor(self.train_set.x_den, dtype=torch.float32, device=device).reshape(1, 1, -1)
        y_min = torch.tensor(self.train_set.y_min, dtype=torch.float32, device=device).reshape(1, -1)
        y_den = torch.tensor(self.train_set.y_den, dtype=torch.float32, device=device).reshape(1, -1)

        window = torch.as_tensor(init_history, dtype=torch.float32, device=device).reshape(seq_len, input_dim)
        preds = []

        for _ in range(steps):
            x_norm = ((window - x_min) / (x_den + 1e-12)).reshape(1, seq_len * input_dim)
            y_hat_norm = self.forward(x_norm)
            y_hat = y_hat_norm * (y_den + 1e-12) + y_min
            preds.append(y_hat.squeeze(0).detach().cpu().numpy())
            window = torch.cat([window[1:], y_hat], dim=0)

        return np.stack(preds, axis=0)

    def forward(self, sequence):
        sequence = sequence.view(-1, self.n_timestep, self.input_dim).transpose(0, 1).contiguous()
        lstm_out, _ = self.xxlstm(sequence)
        return self.final(lstm_out[-1].view(-1, self.hidden_dim))

    def xxlstm(self, x_data, init_states=None):
        if self.batch_first:
            batch_size, seq_length, _ = x_data.size()
        else:
            seq_length, batch_size, _ = x_data.size()

        hidden_seq = []
        if init_states is None:
            h_t = torch.zeros(batch_size, self.hidden_dim, device=x_data.device)
            c_t = torch.zeros(batch_size, self.hidden_dim, device=x_data.device)
        else:
            h_t, c_t = init_states
            h_t = h_t[0].to(x_data.device)
            c_t = c_t[0].to(x_data.device)

        for t in range(seq_length):
            x_t = x_data[:, t, :] if self.batch_first else x_data[t]
            v_t = torch.cat((h_t, x_t), dim=1)
            y_t = self.clayer_in(v_t)
            f_t_vqc = self.vqc_forget(y_t)
            i_t_vqc = self.vqc_input(y_t)
            g_t_vqc = self.vqc_update(y_t)
            o_t_vqc = self.vqc_output(y_t)
            f_t = torch.sigmoid(self.clayer_out_forget(f_t_vqc))
            i_t = torch.sigmoid(self.clayer_out_input(i_t_vqc))
            g_t = torch.tanh(self.clayer_out_update(g_t_vqc))
            o_t = torch.sigmoid(self.clayer_out_output(o_t_vqc))
            c_t = (f_t * c_t) + (i_t * g_t)
            h_t = self.dropout(o_t * torch.tanh(c_t))
            hidden_seq.append(h_t.unsqueeze(0))

        hidden_seq = torch.cat(hidden_seq, dim=0)
        return hidden_seq, (h_t, c_t)

    def vqc_setup(self, dev, wires):
        @qml.qnode(dev, diff_method="best", interface="torch")
        def circuit(inputs, weights):
            for i, feat in enumerate(inputs):
                qml.Hadamard(wires=wires[i])
                qml.RY(torch.atan(feat), wires=wires[i])
                qml.RZ(torch.atan(feat ** 2), wires=wires[i])

            n_qlayer = weights.shape[0]
            n_wire = weights.shape[1]

            for i in range(n_qlayer):
                remaining = [n_wire - 1] * n_wire
                for j in reversed(range(n_wire)):
                    for k in reversed(range(n_wire)):
                        if k != j:
                            qml.CRZ(phi=weights[i][k][remaining[k]], wires=[wires[j], wires[k]])
                            remaining[k] -= 1
                for j in range(n_wire):
                    qml.RX(phi=weights[i][j][-2], wires=wires[j])
                    qml.RZ(phi=weights[i][j][-1], wires=wires[j])

            return [qml.expval(qml.PauliZ(wires=w)) for w in wires]

        weight_shapes = {"weights": (self.depth, self.n_qubits, self.n_qubits + 1)}
        return qml.qnn.TorchLayer(circuit, weight_shapes)
