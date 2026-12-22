"""Print each client's label counts, to check the split is what we meant.
Usage: python check_split.py dirichlet 0.1   |   python check_split.py iid
"""
import sys
import torch
from pytorchexample.task import load_data

partitioner = sys.argv[1] if len(sys.argv) > 1 else "dirichlet"
alpha = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1
alpha = int(alpha) if alpha.is_integer() else alpha   # 10.0 -> 10, same cache name as flwr run
seed, num_clients = 1, 10

print(f"\n{partitioner}, alpha={alpha}, seed={seed}")
print("client " + " ".join(f"{c:>5}" for c in range(10)) + "  total")
for cid in range(num_clients):
    trainloader, _ = load_data(cid, num_clients, 32,
                               partitioner=partitioner, alpha=alpha, seed=seed)
    labels = trainloader.dataset.tensors[1]
    counts = torch.bincount(labels, minlength=10)
    print(f"{cid:>6} " + " ".join(f"{n:>5}" for n in counts.tolist()) + f"  {len(labels):>5}")