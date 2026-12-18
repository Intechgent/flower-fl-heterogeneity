"""pytorchexample: A Flower / PyTorch app."""

import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import DirichletPartitioner
from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Normalize, ToTensor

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

    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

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


def load_data(partition_id: int, num_partitions: int, batch_size: int):
    """Load partition CIFAR10 data."""
    # Only initialize `FederatedDataset` once
    global fds
    if fds is None:
        partitioner = DirichletPartitioner(
            num_partitions=num_partitions,
            partition_by="label",
            alpha=0.1,
            seed=1,
        )
        fds = FederatedDataset(
            dataset="uoft-cs/cifar10",
            partitioners={"train": partitioner},
        )
    partition = fds.load_partition(partition_id)
    # Divide data on each node: 80% train, 20% test
    partition_train_test = partition.train_test_split(test_size=0.2, seed=42)
    # Construct dataloaders
    partition_train_test = partition_train_test.with_transform(apply_transforms)
    trainloader = DataLoader(
        partition_train_test["train"], batch_size=batch_size, shuffle=True
    )
    testloader = DataLoader(partition_train_test["test"], batch_size=batch_size)
    return trainloader, testloader


CACHE_DIR = Path.home() / ".cache" / "fl-heterogeneity"
_test_set = None  # kept in memory after the first load

def load_centralized_dataset():
    """Full CIFAR-10 test set: converted once, then read from disk or memory."""
    global _test_set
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
        for batch in trainloader:
            images = batch["img"].to(device)
            labels = batch["label"].to(device)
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
        for batch in testloader:
            if isinstance(batch, dict):      # client data, old format until step 2
                images, labels = batch["img"], batch["label"]
            else:                            # cached tensors, new format
                images, labels = normalise(batch[0]), batch[1]
            images, labels = images.to(device), labels.to(device)
            outputs = net(images)
            loss += criterion(outputs, labels).item()
            correct += (torch.max(outputs.data, 1)[1] == labels).sum().item()
    accuracy = correct / len(testloader.dataset)
    loss = loss / len(testloader)
    return loss, accuracy
