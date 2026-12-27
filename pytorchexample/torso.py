"""TORSO-21 robot football crops (ball / robot / goalpost / background) for Flower.

Reads the crops made by make_torso_crops.py. Two ways to split them over clients:
- "natural": each client is one robot recording (real non-IID data)
- "iid":     all crops pooled, shuffled and dealt out evenly (the mixed baseline)
"""
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

CACHE_DIR = Path.home() / ".cache" / "fl-heterogeneity"
NUM_CLASSES = 4
_train = None  # all train crops, kept in memory after the first load


def _load_train():
    global _train
    if _train is None:
        _train = torch.load(CACHE_DIR / "torso_train.pt")
    return _train


def load_data(partition_id, num_partitions, batch_size, partitioner="natural", seed=1):
    """One client's train and validation loaders."""
    data = _load_train()
    if partitioner == "natural":
        if num_partitions != len(data["recordings"]):
            raise ValueError(f"'natural' needs num-supernodes={len(data['recordings'])}, "
                             f"one per recording, not {num_partitions}")
        idx = (data["client"] == partition_id).nonzero().flatten()
    elif partitioner == "iid":
        perm = torch.randperm(len(data["y"]), generator=torch.Generator().manual_seed(seed))
        idx = perm[partition_id::num_partitions]
    else:
        raise ValueError(f"TORSO partitioner must be 'natural' or 'iid', not {partitioner!r}")

    # Same 80/20 train/validation split inside each client as for CIFAR
    idx = idx[torch.randperm(len(idx), generator=torch.Generator().manual_seed(42))]
    n_val = len(idx) // 5
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    train_set = TensorDataset(data["x"][train_idx], data["y"][train_idx])
    val_set = TensorDataset(data["x"][val_idx], data["y"][val_idx])
    return (DataLoader(train_set, batch_size=batch_size, shuffle=True),
            DataLoader(val_set, batch_size=batch_size))


def load_test():
    """TORSO-21's own test split: the shared test set for the server."""
    data = torch.load(CACHE_DIR / "torso_test.pt")
    return TensorDataset(data["x"], data["y"])