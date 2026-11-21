import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def get_or_create_split(targets, path, val_size=5000, seed=20261119):
    path = Path(path)
    targets = np.asarray(targets, dtype=np.int64)
    if len(targets) != 50000 or val_size != 5000:
        raise ValueError("Expected the original CIFAR-10 training split and 5,000 validation examples")
    target_hash = hashlib.sha256(targets.tobytes()).hexdigest()
    if path.exists():
        with np.load(path) as archive:
            train = archive["train"].astype(np.int64)
            valid = archive["val"].astype(np.int64)
            if int(archive["seed"]) != seed or str(archive["target_hash"]) != target_hash:
                raise ValueError("Saved split does not match the current dataset and seed")
    else:
        rng = np.random.default_rng(seed)
        reserved = np.arange(1024, dtype=np.int64)
        train_parts, valid_parts = [], []
        for label in range(10):
            initial = reserved[targets[reserved] == label]
            needed = (val_size // 10) - len(initial)
            if needed < 0:
                raise ValueError("Too many reserved examples of class {}".format(label))
            remaining = np.flatnonzero(targets[1024:] == label) + 1024
            rng.shuffle(remaining)
            valid_parts.append(np.r_[initial, remaining[:needed]])
            train_parts.append(remaining[needed:])
        train = np.concatenate(train_parts)
        valid = np.concatenate(valid_parts)
        rng.shuffle(train)
        rng.shuffle(valid)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, train=train, val=valid, seed=seed, target_hash=target_hash)
    if (len(train) != 45000 or len(valid) != val_size
            or np.intersect1d(train, valid).size
            or not np.isin(np.arange(1024), valid).all()):
        raise ValueError("Invalid CIFAR-10 train/validation split")
    fingerprint = hashlib.sha256(
        np.asarray(list(train) + list(valid), dtype=np.int64).tobytes()
    ).hexdigest()[:16]
    return train, valid, fingerprint


def build_loaders(data_dir, split_file, batch_size=128, workers=4,
                  seed=20261119, probe_size=1024):
    data_dir = str(data_dir)
    clean_transform = transforms.ToTensor()
    training_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
    source = datasets.CIFAR10(data_dir, train=True, download=False,
                              transform=clean_transform)
    train_indices, valid_indices, fingerprint = get_or_create_split(
        source.targets, split_file, val_size=5000, seed=seed
    )
    augmented = datasets.CIFAR10(data_dir, train=True, download=False,
                                  transform=training_transform)
    kwargs = {"num_workers": workers, "pin_memory": torch.cuda.is_available()}
    train_loader = DataLoader(
        Subset(augmented, train_indices.tolist()), batch_size=batch_size,
        shuffle=True, generator=torch.Generator().manual_seed(seed),
        drop_last=False, **kwargs
    )
    probe_loader = DataLoader(
        Subset(source, valid_indices[:probe_size].tolist()),
        batch_size=batch_size, shuffle=False, **kwargs
    )
    return train_loader, probe_loader, fingerprint