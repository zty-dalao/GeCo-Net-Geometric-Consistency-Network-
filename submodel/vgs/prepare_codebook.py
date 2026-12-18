"""Convert Dental additive VGS exports to gaussian_codebook training pairs."""
import argparse
import json
from pathlib import Path

import numpy as np

from ..gaussian_codebook.gaussian import read_gt
from ..gaussian_codebook.merge import groups, moments

ROOT = Path(__file__).resolve().parents[2]


def convert(path, side):
    with np.load(path, allow_pickle=False) as f:
        if f["mode"].item() != "additive":
            raise ValueError("Normalized intensity mixing cannot be merged as additive peaks")
        scale = side / 256
        amplitude_range = float(f["data_range"])
        fine = np.column_stack(((f["xyz_vox"] - 127.5) * scale,
                                f["sigma_vox"] * scale, f["quat_wxyz"],
                                f["peak_mu"] / amplitude_range)).astype(np.float32)
    if (fine.shape[1] != 11 or not np.isfinite(fine).all()
            or np.any(fine[:, 3:6] <= 0) or np.any(fine[:, 10] <= 0)):
        raise ValueError(f"Invalid Gaussian parameters in {path}")
    return fine


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--splits", nargs="+", choices=["train","val","test"], default=["train","val"])
    p.add_argument("--limit", type=int)
    p.add_argument("--count", type=int, default=65536)
    p.add_argument("--levels", type=int, default=3)
    p.add_argument("--neighbors", type=int, default=16)
    p.add_argument("--merge", choices=["nearest","attribute","field"], default="attribute")
    p.add_argument("--resolution", type=int, choices=[32,64], default=64)
    a = p.parse_args()
    if a.levels < 1 or a.neighbors < 1 or a.count < 1 or a.count % (2**a.levels):
        p.error("positive levels and neighbors required, count must be divisible by 2**levels")
    splits = json.loads((a.root/"data/dataset_split/dental_split.json").read_text())
    for split in a.splits:
        folder = a.out/split
        folder.mkdir(parents=True, exist_ok=True)
        for patient in splits[split][:a.limit]:
            src = a.source/patient/f"gaussians_{a.count}.npz"
            dest = folder/f"{patient}.npz"
            if dest.exists():
                raise FileExistsError(dest)
            with np.load(src) as f:
                dr = float(f["data_range"])
            gt, side = read_gt(a.root/"dataset/dental/syn_data"/patient, "cpu", dr)
            fine = convert(src, side)
            if len(fine) != a.count:
                raise ValueError(f"Count mismatch in {src}")
            data = groups(fine, a)
            parents = data[f"level{a.levels}"]
            ratio = moments(parents)[0].sum()/moments(fine)[0].sum()
            if not np.isclose(ratio, 1., rtol=1e-5):
                raise ValueError("Gaussian mass changed during merge")
            np.savez(dest, **data, gt=gt[a.resolution].numpy(), side=side, data_range=dr,
                     source=str(src), merge_method=a.merge, merge_neighbors=a.neighbors)
            print(patient, fine.shape, parents.shape, data["children"].shape, "mass ratio", ratio)


if __name__ == "__main__":
    main()
