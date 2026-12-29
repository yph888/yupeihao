#!/usr/bin/env python3
"""Data loading, deterministic transforms and fixed-split helpers for Assignment 5.

The split is the official DermaMNIST split and is never changed.  The only
subsampling done in this project is the *training-only*, nested subsampling
required by the data-size ablation in handout §4.8.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_NAMES_ZH = ["光化性角化病", "基底细胞癌", "良性角化病", "皮肤纤维瘤",
                  "黑色素瘤", "黑色素细胞痣", "血管性病变"]
MEAN = (0.7631, 0.5381, 0.5614)
STD = (0.1366, 0.1543, 0.1692)
NUM_WORKERS = 4


def find_data_path(explicit: Optional[str] = None) -> Path:
    """Find dermamnist_28.npz without relying on the current directory only."""
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f"Data file not found: {p}")
        return p
    env = os.environ.get("DERMA_DATA")
    candidates = [Path(env)] if env else []
    here = Path(__file__).resolve().parent
    candidates += [
        Path.cwd() / "assignment5-data" / "dermamnist_28.npz",
        Path.cwd() / "dermamnist_28.npz",
        here / "assignment5-data" / "dermamnist_28.npz",
        here.parent / "assignment5-data" / "dermamnist_28.npz",
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(
        "dermamnist_28.npz was not found. Put assignment5-data beside this "
        "assignment folder, or pass --data PATH."
    )


def load_arrays(path: str | os.PathLike) -> dict[str, np.ndarray]:
    d = np.load(path)
    out: dict[str, np.ndarray] = {}
    for split in ("train", "val", "test"):
        out[f"{split}_x"] = d[f"{split}_images"].astype(np.uint8)
        out[f"{split}_y"] = d[f"{split}_labels"].ravel().astype(np.int64)
    return out


def class_counts(labels: Iterable[int]) -> list[int]:
    y = np.asarray(list(labels) if not isinstance(labels, np.ndarray) else labels)
    return np.bincount(y, minlength=len(CLASSES)).astype(int).tolist()


class Derma(Dataset):
    """DermaMNIST images with the fixed course train/validation transforms.

    PIL images are created per item inside the data-loader worker.  No random
    operation is performed in the main process, so changing num_workers changes
    the augmentation stream exactly as warned in handout §2.5.  The default of
    four workers is therefore kept for every experiment.
    """

    def __init__(self, images: np.ndarray, labels: np.ndarray, train: bool = False,
                 mask: Optional[str] = None):
        self.images = images
        self.labels = labels
        if mask not in (None, "border", "center"):
            raise ValueError(f"unknown mask mode: {mask}")
        self.mask = mask
        if train:
            self.tf = transforms.Compose([
                transforms.RandomResizedCrop(28, scale=(0.7, 1.0), antialias=True),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.ColorJitter(0.1, 0.1, 0.1, 0.02),
                transforms.ToTensor(),
                transforms.Normalize(MEAN, STD),
            ])
        else:
            self.tf = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(MEAN, STD),
            ])

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int):
        im = self.images[i]
        if self.mask is not None:
            im = apply_mask_single(im, self.mask)
        return self.tf(Image.fromarray(im)), int(self.labels[i])


def apply_mask_single(im: np.ndarray, mode: str) -> np.ndarray:
    """Keep only the 4-pixel frame ('border') or only the centre 20x20 ('center')."""
    out = np.zeros_like(im)
    if mode == "border":
        out[:4, :, :] = im[:4, :, :]
        out[-4:, :, :] = im[-4:, :, :]
        out[:, :4, :] = im[:, :4, :]
        out[:, -4:, :] = im[:, -4:, :]
    elif mode == "center":
        out[4:24, 4:24, :] = im[4:24, 4:24, :]
    else:
        raise ValueError(mode)
    return out


def apply_mask(images: np.ndarray, mode: str) -> np.ndarray:
    return np.stack([apply_mask_single(im, mode) for im in images])


def make_loaders(arrays: dict[str, np.ndarray], batch_size: int = 128,
                 num_workers: int = NUM_WORKERS, train_mask: Optional[str] = None,
                 eval_mask: Optional[str] = None, persistent_workers: bool = False,
                 emulated_workers: bool = False):
    """Build loaders with the exact reference ordering and worker count.

    Keeping this function as the single construction site is deliberate: the
    DataLoader iterator consumes the global PyTorch RNG for worker base seeds,
    so even the validation iterator participates in the reference random stream.
    """
    tr = Derma(arrays["train_x"], arrays["train_y"], train=True, mask=train_mask)
    va = Derma(arrays["val_x"], arrays["val_y"], train=False, mask=eval_mask)
    te = Derma(arrays["test_x"], arrays["test_y"], train=False, mask=eval_mask)
    if emulated_workers:
        train_loader = ReferenceShuffleLoader(
            tr, batch_size=batch_size, num_workers=num_workers,
            drop_last=True, pin_memory=True,
        )
        val_loader = DataLoader(va, batch_size=256, num_workers=0)
        test_loader = DataLoader(te, batch_size=256, num_workers=0)
    else:
        train_loader = DataLoader(
            tr, batch_size=batch_size, shuffle=True, num_workers=num_workers,
            drop_last=True, pin_memory=True,
            persistent_workers=persistent_workers and num_workers > 0,
        )
        val_loader = DataLoader(
            va, batch_size=256, num_workers=num_workers,
            persistent_workers=persistent_workers and num_workers > 0,
        )
        test_loader = DataLoader(
            te, batch_size=256, num_workers=num_workers,
            persistent_workers=persistent_workers and num_workers > 0,
        )
    return train_loader, val_loader, test_loader


class ReferenceShuffleLoader:
    """Bit-exact, spawn-free emulation of the reference 4-worker train loader.

    Windows process startup made the course's literal ``num_workers=4``
    DataLoader take about 50 s per epoch at this site.  A fresh worker seeds
    torch with ``base_seed + worker_id`` and then processes the batch indices
    assigned round-robin.  This class reproduces that computation, including
    the two main-RNG draws made by the multi-worker DataLoader iterator and by
    RandomSampler, while running the identical torchvision transforms in the
    main process.  ``tests in the report`` compare its batches bit-for-bit with
    the literal reference loader.  Pass ``emulated_workers=False`` to use the
    standard PyTorch DataLoader directly.
    """

    def __init__(self, dataset, batch_size: int, num_workers: int = NUM_WORKERS,
                 drop_last: bool = True, pin_memory: bool = False):
        self.dataset, self.batch_size = dataset, batch_size
        self.num_workers, self.drop_last = num_workers, drop_last
        self.pin_memory = pin_memory

    def __len__(self):
        n = len(self.dataset)
        return n // self.batch_size if self.drop_last else (n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.dataset)
        # DataLoader._MultiProcessingDataLoaderIter draws this before
        # RandomSampler.__iter__ draws its generator seed.
        base_seed = int(torch.empty((), dtype=torch.int64).random_().item())
        sampler_seed = int(torch.empty((), dtype=torch.int64).random_().item())
        generator = torch.Generator()
        generator.manual_seed(sampler_seed)
        order = torch.randperm(n, generator=generator).tolist()
        if self.drop_last:
            n_use = n // self.batch_size * self.batch_size
            order = order[:n_use]
        batches = [order[i:i + self.batch_size] for i in range(0, len(order), self.batch_size)]

        worker_states = []
        for worker_id in range(self.num_workers):
            g = torch.Generator()
            g.manual_seed(base_seed + worker_id)
            worker_states.append(g.get_state())
        # State to restore after each batch, so training code outside the
        # loader sees exactly the main-process RNG state of the reference loop.
        main_state = torch.get_rng_state()
        for j, indices in enumerate(batches):
            worker_id = j % self.num_workers
            torch.set_rng_state(worker_states[worker_id])
            xs, ys = [], []
            for i in indices:
                x, y = self.dataset[i]
                xs.append(x)
                ys.append(y)
            worker_states[worker_id] = torch.get_rng_state()
            torch.set_rng_state(main_state)
            x = torch.stack(xs, 0)
            if self.pin_memory and torch.cuda.is_available():
                x = x.pin_memory()
            yield x, torch.tensor(ys, dtype=torch.int64)


def nested_subset(arrays: dict[str, np.ndarray], fraction: float,
                  seed: int = 0) -> dict[str, np.ndarray]:
    """Deterministic nested training subset; validation/test stay untouched."""
    n = len(arrays["train_y"])
    k = int(np.floor(n * fraction))
    if fraction >= 1.0:
        return arrays
    order = np.random.RandomState(seed).permutation(n)
    idx = np.sort(order[:k])
    out = dict(arrays)
    out["train_x"] = arrays["train_x"][idx]
    out["train_y"] = arrays["train_y"][idx]
    return out
