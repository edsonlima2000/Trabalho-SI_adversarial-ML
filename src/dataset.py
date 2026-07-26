from typing import Optional

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from .config import DATA_DIR, SETTINGS


def get_dataset(train: bool, limit: Optional[int] = None) -> Dataset:
    dataset = datasets.FashionMNIST(
        root=DATA_DIR,
        train=train,
        download=True,
        transform=transforms.ToTensor(),
    )
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit deve ser positivo")
        generator = torch.Generator().manual_seed(SETTINGS.seed)
        indices = torch.randperm(len(dataset), generator=generator)[:limit].tolist()
        return Subset(dataset, indices)
    return dataset


def get_data_loader(
    train: bool,
    batch_size: int = SETTINGS.batch_size,
    limit: Optional[int] = None,
) -> DataLoader:
    dataset = get_dataset(train=train, limit=limit)
    generator = torch.Generator().manual_seed(SETTINGS.seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=SETTINGS.num_workers,
        generator=generator,
    )
