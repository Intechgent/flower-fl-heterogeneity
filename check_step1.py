import torch
from datasets import load_dataset
from pytorchexample.task import images_to_uint8, normalise, pytorch_transforms

imgs = load_dataset("uoft-cs/cifar10", split="test[:100]")["img"]
new = normalise(images_to_uint8(imgs))
old = torch.stack([pytorch_transforms(i) for i in imgs])
print(new.shape, torch.equal(new, old))