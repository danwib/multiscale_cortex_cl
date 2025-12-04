from dataclasses import dataclass
from typing import Iterable, Tuple

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


def _subset_by_labels(dataset: Dataset, labels: Iterable[int]) -> Subset:
    if not hasattr(dataset, "targets"):
        raise ValueError("Dataset must expose a 'targets' attribute for filtering.")
    labels_tensor = torch.as_tensor(labels)
    targets = torch.as_tensor(dataset.targets)
    mask = torch.isin(targets, labels_tensor)
    indices = torch.nonzero(mask, as_tuple=False).flatten().tolist()
    return Subset(dataset, indices)


def get_split_mnist(
    data_dir: str,
    batch_size: int,
    num_workers: int = 2,
) -> Tuple[DataLoader, DataLoader]:
    """Return SplitMNIST loaders for tasks 0-4 and 5-9."""
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )
    mnist_train = datasets.MNIST(
        root=data_dir,
        train=True,
        transform=transform,
        download=True,
    )
    task1_ds = _subset_by_labels(mnist_train, range(0, 5))
    task2_ds = _subset_by_labels(mnist_train, range(5, 10))
    loader_args = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=True)
    task1_loader = DataLoader(task1_ds, shuffle=True, **loader_args)
    task2_loader = DataLoader(task2_ds, shuffle=True, **loader_args)
    return task1_loader, task2_loader


class ParityMNIST(Dataset):
    def __init__(self, root: str, train: bool, transform=None):
        self.base = datasets.MNIST(root=root, train=train, download=True, transform=transform)
        self.data = self.base.data
        self.targets = (self.base.targets % 2).long()

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx):
        img, _ = self.base[idx]
        return img, self.targets[idx]


def get_task3_parity_dataset(data_dir: str, train: bool = True):
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )
    return ParityMNIST(root=data_dir, train=train, transform=transform)


class ReplayBuffer(Dataset):
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.data = []
        self.ptr = 0

    def __len__(self):
        return len(self.data)

    def add(self, sample):
        if len(self.data) < self.capacity:
            self.data.append(sample)
        else:
            self.data[self.ptr] = sample
            self.ptr = (self.ptr + 1) % self.capacity

    def sample(self, batch_size: int):
        if len(self.data) == 0:
            return None
        indices = torch.randint(0, len(self.data), (batch_size,))
        batch = [self.data[i] for i in indices]
        xs = torch.stack([b[0] for b in batch])
        ys = torch.tensor([b[1] for b in batch], dtype=torch.long)
        task_ids = torch.tensor([b[2] for b in batch], dtype=torch.long)
        return xs, ys, task_ids


@dataclass
class TaskBuffer:
    data: torch.Tensor
    targets: torch.Tensor

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        idx = torch.randint(0, len(self.data), (batch_size,), device=self.data.device)
        return self.data[idx], self.targets[idx]

    def to(self, device: torch.device) -> "TaskBuffer":
        return TaskBuffer(self.data.to(device), self.targets.to(device))

    def __len__(self) -> int:
        return self.data.shape[0]


def build_task_buffer(
    dataset: Dataset,
    samples_per_class: int,
    class_labels: Iterable[int],
    device: torch.device,
) -> TaskBuffer:
    """Create a small rehearsal buffer balanced across the provided class labels."""
    labels = list(class_labels)
    collected_per_class = {cls: 0 for cls in labels}
    xs = []
    ys = []
    for x, y in dataset:
        label = int(y)
        if label not in collected_per_class:
            continue
        if collected_per_class[label] >= samples_per_class:
            continue
        xs.append(x)
        ys.append(label)
        collected_per_class[label] += 1
        if all(count >= samples_per_class for count in collected_per_class.values()):
            break
    if len(xs) == 0:
        raise ValueError("Failed to build buffer; no samples collected.")
    data = torch.stack(xs).to(device)
    targets = torch.tensor(ys, device=device, dtype=torch.long)
    return TaskBuffer(data=data, targets=targets)
