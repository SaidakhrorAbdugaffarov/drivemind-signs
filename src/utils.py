import os
import json
import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import transforms, datasets

def set_seed(seed: int = 42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def save_json(path: str, obj: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def get_datasets(data_dir: str, image_size: int = 224):
    """
    Try GTSRB first. If not available in this torchvision, fallback to CIFAR10.
    """
    train_tfms = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.1),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    test_tfms = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    # Option A: GTSRB
    if hasattr(datasets, "GTSRB"):
        train_ds = datasets.GTSRB(root=data_dir, split="train", download=True, transform=train_tfms)
        test_ds  = datasets.GTSRB(root=data_dir, split="test", download=True, transform=test_tfms)
        class_names = [str(i) for i in range(43)]  # у GTSRB 43 класса
        dataset_name = "GTSRB"
        return train_ds, test_ds, class_names, dataset_name

    # Option B: CIFAR-10 fallback
    train_full = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=train_tfms)
    test_ds    = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=test_tfms)
    class_names = train_full.classes
    dataset_name = "CIFAR10"
    return train_full, test_ds, class_names, dataset_name

def make_loaders(train_ds, test_ds, batch_size=64, val_ratio=0.1, seed=42):
    gen = torch.Generator().manual_seed(seed)
    val_size = int(len(train_ds) * val_ratio)
    train_size = len(train_ds) - val_size
    train_subset, val_subset = random_split(train_ds, [train_size, val_size], generator=gen)

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, val_loader, test_loader
