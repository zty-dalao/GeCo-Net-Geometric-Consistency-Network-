"""Patch dataset over ground-truth dental volumes, for VQ-AE pretraining.

Only the **train** split from ``data/dataset_split/dental_split.json`` is used by
default: the VQ autoencoder sees nothing from ``val``/``test``, so a later
fine-tune on sparse projections cannot leak evaluation volumes into the codebook.

Volumes are ``y = mu`` (already converted by ``DRR_simulation.py``), so they are
scaled by ``clamp_max`` into approximately ``[0, 1]`` before the network.

Reading ``.nii.gz`` on every sample is far too slow for random patches, so on
first use each volume is converted once to a ``float16`` ``.npy`` file which is
then memory-mapped for cheap random access.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

__all__ = ["DentalPatchDataset"]

_NPY_CACHE: dict[str, np.ndarray] = {}
_MAX_CACHED_VOLUMES = 256


def _load_volume(path: Path, cache_dir: Path | None = None) -> np.ndarray:
    """Load ``gt_volume.nii.gz`` as a ``float16`` array, caching both the .npy
    copy on disk and the (memory-mapped) array in memory.

    The in-memory cache matters: ``np.load(..., mmap_mode='r')`` opens a new
    mapping on every call, so without it a 50-epoch run leaks tens of thousands
    of file handles.

    ``cache_dir`` lets the (roughly 32 MB per volume) ``.npy`` copies live
    somewhere writable when the dataset directory is mounted read-only.
    """
    key = f"{path}|{cache_dir}"
    cached = _NPY_CACHE.get(key)
    if cached is not None:
        return cached

    stem = path.with_suffix("").with_suffix("")      # drop .nii.gz
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        npy_path = cache_dir / (stem.parent.name + ".npy")
    else:
        npy_path = stem.with_name(stem.name + ".npy")

    if not npy_path.exists():
        import SimpleITK as sitk

        arr = sitk.GetArrayFromImage(sitk.ReadImage(str(path))).astype(np.float16)
        # include the pid so concurrent jobs cannot clobber each other's temp file
        tmp = f"{npy_path}.{os.getpid()}.tmp.npy"
        np.save(tmp, arr)
        os.replace(tmp, npy_path)

    volume = np.load(npy_path, mmap_mode="r")
    if len(_NPY_CACHE) >= _MAX_CACHED_VOLUMES:
        _NPY_CACHE.pop(next(iter(_NPY_CACHE)))
    _NPY_CACHE[key] = volume
    return volume


class DentalPatchDataset(Dataset):
    """Random patches from dental GT volumes.

    Args:
        dataroot: directory holding ``<case>/gt_volume.nii.gz``.
        split_json: dataset split file (dental_split.json).
        split: which split list to use; ``train`` for VQ-AE pretraining.
        patch: cubic patch size. 128 keeps activation memory around 1.5 GB.
        samples_per_volume: how many patches to draw per volume per "epoch".
        clamp_max: mu value mapped to 1.0 (dataset specific, from conf/train.conf).
        augment: random flips and 90-degree axial rotations.
        min_mean_mu: patches whose mean attenuation is below this are resampled;
            empty air patches teach the codebook nothing.
    """

    def __init__(
        self,
        dataroot: str = "dataset/dental/syn_data",
        split_json: str = "data/dataset_split/dental_split.json",
        split: str = "train",
        patch: int = 128,
        samples_per_volume: int = 8,
        clamp_max: float = 0.09009,
        augment: bool = True,
        min_mean_mu: float = 1e-4,
        limit_volumes: int | None = None,
        cases: Sequence[str] | None = None,
        cache_dir: str | None = None,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.dataroot = Path(dataroot)
        self.patch = int(patch)
        self.samples_per_volume = int(samples_per_volume)
        self.clamp_max = float(clamp_max)
        self.augment = bool(augment)
        self.min_mean_mu = float(min_mean_mu)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.seed = int(seed)
        self.epoch = 0
        if self.patch < 4 or self.patch % 4 or self.samples_per_volume < 1 or self.clamp_max <= 0:
            raise ValueError('patch must be >=4 and divisible by 4; samples and clamp_max must be positive')

        if cases is not None:
            self.cases = list(cases)
        else:
            with open(split_json, "r", encoding="utf-8") as f:
                data = json.load(f)
            if split not in data:
                raise KeyError(f"split {split!r} not in {split_json}; have {sorted(data)}")
            self.cases = list(data[split])

        if limit_volumes is not None:
            self.cases = self.cases[: int(limit_volumes)]

        self.paths = [self.dataroot / case / "gt_volume.nii.gz" for case in self.cases]
        missing = [str(p) for p in self.paths if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} of {len(self.paths)} volumes are missing, e.g. {missing[:3]}"
            )

    def __len__(self) -> int:
        return len(self.paths) * self.samples_per_volume

    def _random_patch(self, volume: np.ndarray, rng=None) -> np.ndarray:
        rng = np.random if rng is None else rng
        d, h, w = volume.shape
        p = self.patch
        if min(d, h, w) < p:
            raise ValueError(f"volume {volume.shape} smaller than patch {p}")
        for _ in range(8):
            dz = rng.randint(0, d - p + 1)
            dy = rng.randint(0, h - p + 1)
            dx = rng.randint(0, w - p + 1)
            patch = np.asarray(volume[dz:dz + p, dy:dy + p, dx:dx + p], dtype=np.float32)
            if patch.mean() >= self.min_mean_mu:
                return patch
        return patch  # fall back to the last draw

    def __getitem__(self, index: int) -> Tensor:
        case_index = index // self.samples_per_volume
        # Independent of worker timing; validation fixes epoch=0. Resume can
        # replay/skip prior batches without changing subsequent random patches.
        rng = np.random.RandomState(np.random.SeedSequence([self.seed, self.epoch, index]).generate_state(1)[0])
        volume = _load_volume(self.paths[case_index], self.cache_dir)
        patch = self._random_patch(volume, rng)

        if self.augment:
            if rng.rand() < 0.5:
                patch = patch[::-1]
            if rng.rand() < 0.5:
                patch = patch[:, ::-1]
            if rng.rand() < 0.5:
                patch = patch[:, :, ::-1]
            k = rng.randint(0, 4)
            if k:
                patch = np.rot90(patch, k, axes=(1, 2))

        patch = np.clip(patch, 0.0, self.clamp_max) / self.clamp_max
        if not np.isfinite(patch).all():
            raise FloatingPointError(f'non-finite volume patch: {self.paths[case_index]}')
        return torch.from_numpy(np.ascontiguousarray(patch)).unsqueeze(0)   # [1, p, p, p]


def collate(batch: Iterable[Tensor]) -> Tensor:
    return torch.stack(list(batch), dim=0)
