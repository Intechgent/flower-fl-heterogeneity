"""pytorchexample: A Flower / PyTorch app."""

import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import DirichletPartitioner, IidPartitioner
from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset
from torchvision.transforms import Compose, Normalize, ToTensor

from pytorchexample import torso

NUM_CLASSES = {"cifar10": 10, "torso": torso.NUM_CLASSES}

def images_to_uint8(images):
    """List of PIL images -> uint8 tensor (N, 3, 32, 32). Done once."""
    arr = np.stack([np.asarray(img.convert("RGB"), dtype=np.uint8) for img in images])  # shape (N, 32, 32, 3)
    x = torch.from_numpy(arr)
    return x.permute(0, 3, 1, 2).contiguous()   # -> (N, 3, 32, 32)

def normalise(x):
    """uint8 batch -> float, same maths as ToTensor + Normalize."""
    return x.float().div(255).sub(0.5).div(0.5)

def set_seed(seed: int = 1):
    """Fix all random sources for reproducible runs."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

class Net(nn.Module):
    """Model (simple CNN adapted from 'PyTorch: A 60 Minute Blitz')"""
    def __init__(self, num_classes: int = 10):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 16 * 5 * 5)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


fds = None  # Cache FederatedDataset

pytorch_transforms = Compose([ToTensor(), Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])


def apply_transforms(batch):
    """Apply transforms to the partition from FederatedDataset."""
    batch["img"] = [pytorch_transforms(img) for img in batch["img"]]
    return batch


def load_data(partition_id: int, num_partitions: int, batch_size: int,
              partitioner: str = "dirichlet", alpha: float = 0.1, seed: int = 1,
              dataset: str = "cifar10"):
    """Client data: converted once per partition, then read from disk or memory."""
    if dataset == "torso":
        return torso.load_data(partition_id, num_partitions, batch_size, partitioner, seed)   
    if partition_id not in _partitions:
        if partitioner == "iid":
            folder = CACHE_DIR / f"iid_s{seed}_n{num_partitions}"
        else:
            folder = CACHE_DIR / f"dir_a{alpha}_s{seed}_n{num_partitions}"
        path = folder / f"partition_{partition_id}.pt"
        if path.exists():
            x_tr, y_tr, x_te, y_te = torch.load(path)
        else:
            if partitioner == "iid":
                part = IidPartitioner(num_partitions=num_partitions)
            else:
                part = DirichletPartitioner(
                    num_partitions=num_partitions, partition_by="label",
                    alpha=alpha, seed=seed,
                )
            fds = FederatedDataset(dataset="uoft-cs/cifar10",
                                   partitioners={"train": part},
                                   seed=42 if partitioner == "dirichlet" else seed)
            split = fds.load_partition(partition_id).train_test_split(test_size=0.2, seed=42)
            x_tr = images_to_uint8(split["train"]["img"])
            y_tr = torch.tensor(split["train"]["label"], dtype=torch.int64)
            x_te = images_to_uint8(split["test"]["img"])
            y_te = torch.tensor(split["test"]["label"], dtype=torch.int64)
            folder.mkdir(parents=True, exist_ok=True)
            torch.save((x_tr, y_tr, x_te, y_te), path)
        _partitions[partition_id] = (TensorDataset(x_tr, y_tr), TensorDataset(x_te, y_te))

    train_set, val_set = _partitions[partition_id]
    trainloader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    valloader = DataLoader(val_set, batch_size=batch_size)
    return trainloader, valloader


CACHE_DIR = Path.home() / ".cache" / "fl-heterogeneity"
_test_set = None  # kept in memory after the first load
_partitions = {}      # partition_id -> (train set, val set), kept in memory

def load_centralized_dataset(dataset: str = "cifar10"):
    """Full CIFAR-10 test set: converted once, then read from disk or memory."""
    global _test_set
    if _test_set is None and dataset == "torso":
        _test_set = torso.load_test()    
    if _test_set is None:
        path = CACHE_DIR / "cifar10_test.pt"
        if path.exists():
            x, y = torch.load(path)
        else:
            test_dataset = load_dataset("uoft-cs/cifar10", split="test")
            x = images_to_uint8(test_dataset["img"])
            y = torch.tensor(test_dataset["label"], dtype=torch.int64)
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            torch.save((x, y), path)
        _test_set = TensorDataset(x, y)
    return DataLoader(_test_set, batch_size=128)


def train(net, trainloader, epochs, lr, device):
    """Train the model on the training set."""
    net.to(device)  # move model to GPU if available
    criterion = torch.nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9)
    net.train()
    running_loss = 0.0
    for _ in range(epochs):
        for images, labels in trainloader:
            images, labels = normalise(images).to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(net(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
    avg_trainloss = running_loss / (epochs * len(trainloader))
    return avg_trainloss

def test(net, testloader, device):
    """Validate the model on the test set."""
    net.to(device)
    criterion = torch.nn.CrossEntropyLoss()
    correct, loss = 0, 0.0
    with torch.no_grad():
        for images, labels in testloader:
            images, labels = normalise(images).to(device), labels.to(device)
            outputs = net(images)
            loss += criterion(outputs, labels).item()
            correct += (torch.max(outputs.data, 1)[1] == labels).sum().item()
    accuracy = correct / len(testloader.dataset)
    loss = loss / len(testloader)
    return loss, accuracy
