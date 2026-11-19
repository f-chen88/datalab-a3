import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def split_fingerprint(train, val):
    return hashlib.sha256(np.asarray(list(train) + list(val), dtype=np.int64).tobytes()).hexdigest()[:16]


def get_or_create_split(targets, path, val_size=5000, seed=20261119):
    path = Path(path)
    targets = np.asarray(targets, dtype=np.int64)
    if len(targets) != 50000 or val_size % 10:
        raise ValueError("Expected CIFAR-10 training data and validation size divisible by 10")
    target_hash = hashlib.sha256(targets.tobytes()).hexdigest()
    if path.exists():
        with np.load(path) as archive:
            train = archive["train"].astype(np.int64)
            val = archive["val"].astype(np.int64)
            if str(archive["target_hash"]) != target_hash:
                raise ValueError("The stored split does not match the current dataset")
            if int(archive["seed"]) != seed or len(val) != val_size:
                raise ValueError("Existing split configuration differs; do not silently replace it")
    else:
        rng = np.random.default_rng(seed)
        train_parts, val_parts = [], []
        reserved = np.arange(1024, dtype=np.int64)
        for label in range(10):
            reserved_for_label = reserved[targets[reserved] == label]
            needed = val_size // 10 - len(reserved_for_label)
            if needed < 0:
                raise ValueError("Reserved starter validation exceeds stratified allocation")
            remaining = np.flatnonzero(targets[1024:] == label) + 1024
            rng.shuffle(remaining)
            val_parts.append(np.r_[reserved_for_label, remaining[:needed]])
            train_parts.append(remaining[needed:])
        train = np.concatenate(train_parts)
        val = np.concatenate(val_parts)
        rng.shuffle(train)
        rng.shuffle(val)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, train=train, val=val, seed=seed, target_hash=target_hash)
    assert np.isin(np.arange(1024), val).all(), "Starter validation must never leak into training"
    assert len(np.intersect1d(train, val)) == 0
    assert len(train) + len(val) == len(targets)
    assert len(np.unique(np.r_[train, val])) == len(targets)
    return train, val, split_fingerprint(train, val)


def build_loaders(data_dir, split_file, batch_size=128, workers=2,
                  val_size=5000, seed=20261119, train_limit=None,
                  probe_size=256, download=True):
    data_dir = str(data_dir)
    clean_transform = transforms.ToTensor()
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
    source = datasets.CIFAR10(data_dir, train=True, download=download, transform=clean_transform)
    train_idx, val_idx, fingerprint = get_or_create_split(source.targets, split_file, val_size, seed)
    if train_limit is not None:
        train_idx = train_idx[:train_limit]
    augmented = datasets.CIFAR10(data_dir, train=True, download=False, transform=train_transform)
    train_data = Subset(augmented, train_idx.tolist())
    valid_data = Subset(source, val_idx.tolist())
    probe_data = Subset(source, val_idx[:min(probe_size, len(val_idx))].tolist())
    loader_kwargs = dict(num_workers=workers, pin_memory=torch.cuda.is_available())
    train_generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True,
                              drop_last=False, generator=train_generator, **loader_kwargs)
    valid_loader = DataLoader(valid_data, batch_size=batch_size, shuffle=False, **loader_kwargs)
    probe_loader = DataLoader(probe_data, batch_size=batch_size, shuffle=False, **loader_kwargs)
    return {
        "train": train_loader,
        "validation": valid_loader,
        "probe": probe_loader,
        "fingerprint": fingerprint,
        "train_size": len(train_data),
        "validation_size": len(valid_data),
        "probe_size": len(probe_data),
    }


def build_test_loader(data_dir, batch_size=128, workers=2, download=False,
                      allow_final_test=False):
    if not allow_final_test:
        raise PermissionError("Explicitly enable final test evaluation after all model selection is frozen")
    source = datasets.CIFAR10(str(data_dir), train=False, download=download,
                              transform=transforms.ToTensor())
    return DataLoader(source, batch_size=batch_size, shuffle=False, num_workers=workers)