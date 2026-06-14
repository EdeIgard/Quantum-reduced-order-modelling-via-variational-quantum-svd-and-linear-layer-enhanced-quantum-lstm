import numpy as np
import torch
from torch.utils.data import Dataset


class TimeSeriesDataset(Dataset):
    def __init__(self, split, config):
        super().__init__()
        self.seq_length = config["seq_length"]
        self.input_dim = config["input_dim"]
        self.train_ratio = config["train_ratio"]
        self.val_ratio = config["val_ratio"]

        arr = np.load(config["data_dir"])
        if arr.ndim != 2:
            raise ValueError(f"Expect 2D array, got {arr.shape}")

        if arr.shape[1] == self.input_dim:
            data = arr
        elif arr.shape[0] == self.input_dim:
            data = arr.T
        else:
            raise ValueError(f"input_dim={self.input_dim} mismatch: {arr.shape}")

        time_steps, point_count = data.shape
        if time_steps <= self.seq_length:
            raise ValueError(f"seq_length({self.seq_length}) must be < time_steps({time_steps})")

        total = time_steps - self.seq_length
        self.total = total
        x0_all = np.zeros((total, self.seq_length * point_count), dtype=np.float32)
        y0_all = np.zeros((total, point_count), dtype=np.float32)

        for i in range(total):
            x0_all[i] = data[i:i + self.seq_length].reshape(-1)
            y0_all[i] = data[i + self.seq_length]

        train_end = int(total * self.train_ratio)
        val_end = int(total * (self.train_ratio + self.val_ratio))

        if not 0 < train_end <= total:
            raise ValueError("Bad train_ratio leads to empty train set.")
        if not train_end <= val_end <= total:
            raise ValueError("Bad val_ratio.")

        x_train = x0_all[:train_end].reshape(-1, self.seq_length, point_count)
        y_train = y0_all[:train_end]
        eps = 1e-8

        x_min = x_train.min(axis=(0, 1), keepdims=True)
        x_den = np.maximum(x_train.max(axis=(0, 1), keepdims=True) - x_min, eps)
        y_min = y_train.min(axis=0, keepdims=True)
        y_den = np.maximum(y_train.max(axis=0, keepdims=True) - y_min, eps)

        def scale_x(values):
            values = values.reshape(-1, self.seq_length, point_count)
            values = (values - x_min) / x_den
            return values.reshape(-1, self.seq_length * point_count)

        def scale_y(values):
            return (values - y_min) / y_den

        x_all = scale_x(x0_all)
        y_all = scale_y(y0_all)

        if split == "train":
            x_data, y_data = x_all[:train_end], y_all[:train_end]
            x0_data, y0_data = x0_all[:train_end], y0_all[:train_end]
        elif split == "val":
            x_data, y_data = x_all[train_end:val_end], y_all[train_end:val_end]
            x0_data, y0_data = x0_all[train_end:val_end], y0_all[train_end:val_end]
        elif split == "test":
            x_data, y_data = x_all[val_end:], y_all[val_end:]
            x0_data, y0_data = x0_all[val_end:], y0_all[val_end:]
        else:
            raise ValueError("split must be train, val, or test")

        self.X = torch.tensor(x_data, dtype=torch.float32)
        self.Y = torch.tensor(y_data, dtype=torch.float32)
        self.X0 = torch.tensor(x0_data, dtype=torch.float32)
        self.Y0 = torch.tensor(y0_data, dtype=torch.float32)
        self.x_min = x_min
        self.x_den = x_den
        self.y_min = y_min
        self.y_den = y_den

    def normalize(self, values, target="y"):
        if isinstance(values, np.ndarray):
            values = torch.from_numpy(values)
        if target == "y":
            return (values - torch.from_numpy(self.y_min)) / torch.from_numpy(self.y_den)
        if target == "x":
            return (values - torch.from_numpy(self.x_min)) / torch.from_numpy(self.x_den)
        raise ValueError("target must be x or y")

    def denormalize(self, values, target="y"):
        if isinstance(values, np.ndarray):
            values = torch.from_numpy(values)
        if target == "y":
            return values * torch.from_numpy(self.y_den) + torch.from_numpy(self.y_min)
        if target == "x":
            return values * torch.from_numpy(self.x_den) + torch.from_numpy(self.x_min)
        raise ValueError("target must be x or y")

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]
