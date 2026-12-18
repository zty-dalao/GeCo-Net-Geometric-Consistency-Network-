"""Standalone dental empty-ray experiment. Ratios in CSV are fractions."""
import argparse
import csv
import json
from pathlib import Path
from datetime import datetime
from time import perf_counter

import numpy as np
import SimpleITK as sitk

if __package__:
    from .native import load_dda
else:
    from native import load_dda

ROOT = Path(__file__).resolve().parents[2]


def prepare(proj, vectors, size, pooling):
    v, h, w = proj.shape
    if h != w or size <= 0 or h % size:
        raise ValueError("resolution must divide the native square detector size")
    s = h // size
    blocks = proj.reshape(v, size, s, size, s)
    if pooling == "sample":
        values = blocks[:, :, s//2, :, s//2]
        offset = s//2
    else:
        values = getattr(np, pooling)(blocks, axis=(2, 4))
        offset = (s-1)/2
    axis = np.arange(size)*s + offset - (w-1)/2
    u, row = np.meshgrid(axis, axis)
    src, det, du, dv = np.split(vectors[:, None, None, :], 4, axis=-1)
    pixels = det + u[..., None]*du + row[..., None]*dv
    rays = np.concatenate([np.broadcast_to(src, pixels.shape), pixels], axis=-1)
    return np.ascontiguousarray(rays.reshape(-1, 6), dtype=np.float64), np.ascontiguousarray(values.ravel(), dtype=np.float32)


def ratio(a, b):
    return float(a/b) if b else float("nan")


def compare(keep, gt, volume):
    tp = np.count_nonzero(keep & gt)
    fn = np.count_nonzero(gt) - tp
    fp = np.count_nonzero(keep) - tp
    tn = keep.size - tp - fp - fn
    return dict(tp=tp, fn=fn, fp=fp, tn=tn,
                excluded=(fn+tn)/keep.size, tissue_error=ratio(fn,tp+fn),
                recall=ratio(tp,tp+fn), air_removed=ratio(tn,tn+fp),
                diff=ratio(fp+fn,tp+fn), iou=ratio(tp,tp+fp+fn),
                attenuation_loss=ratio(volume.sum(where=~keep, dtype=np.float64),
                                       volume.sum(dtype=np.float64)))


def save_mask(folder, name, arr, ref):
    folder.mkdir(exist_ok=True, parents=True)
    image = sitk.GetImageFromArray(arr.astype(np.uint8))
    image.CopyInformation(ref)
    sitk.WriteImage(image, str(folder / (name+".nii.gz")), True)


def evaluate(args, dll, case, out, extra_gt=None):
    path = args.datadir / case
    meta = json.loads((path / "transforms.json").read_text())
    ref = sitk.ReadImage(str(path/"gt_volume.nii.gz"))
    volume = sitk.GetArrayFromImage(ref).astype(np.float32, copy=False)
    np.maximum(volume, 0, out=volume)
    gt = volume > args.gt_threshold
    n = len(gt)
    if gt.shape != (n,n,n) or meta["volume_resolution"] != [n]*3 or not np.isfinite(volume).all():
        raise ValueError(f"{case} invalid cubic GT")
    origin = np.asarray(meta["volume_origin"], dtype=np.float64)
    spacing = np.asarray(meta["volume_phy"], dtype=np.float64)/n
    if origin.shape != (3,) or spacing.shape != (3,) or not (spacing > 0).all():
        raise ValueError("invalid geometry")
    if args.save_masks:
        save_mask(out/case, "gt_mask", gt, ref)
    proj = sitk.GetArrayFromImage(sitk.ReadImage(str(path/"proj.nii.gz")))
    total = int(round(360/meta["angle_per_view"]))
    if proj.shape != (total,*meta["proj_resolution"][::-1]) or meta["start"] != 0:
        raise ValueError("expected complete dental 0-360 scan")
    th = np.asarray(args.thresholds, dtype=np.float32)
    for views in args.views:
        if not 0 < views <= total:
            raise ValueError("invalid number of views")
        ids = np.linspace(0, total, views, endpoint=False, dtype=int)
        vecs = np.array([meta["frames"][i]["vec"] for i in ids], dtype=np.float64)
        selected = np.maximum(proj[ids], 0)
        if vecs.shape != (views,12) or not np.isfinite(vecs).all() or not np.isfinite(selected).all():
            raise ValueError("invalid projections or poses")
        for res in args.resolution:
            start = perf_counter()
            rays, vals = prepare(selected, vecs, res, args.pool)
            minimum = np.full(gt.shape, np.inf, np.float32)
            lengths = np.zeros(len(vals))
            common = (n, origin, spacing, len(vals), rays, vals, minimum)
            dll.carve(*common, lengths)
            carved = perf_counter()
            removed = np.zeros((len(vals), len(th)))
            dll.depth(*common, len(th), th, removed)
            finished = perf_counter()
            hit = lengths > 0
            for k, eps in enumerate(th):
                empty = vals <= eps
                keep = minimum > eps
                row = dict(case=case, views=views, resolution=res, threshold=args.thresholds[k],
                           pool=args.pool, gt_threshold=args.gt_threshold,
                           rays=len(vals), hits=int(hit.sum()), empty=empty.mean(),
                           empty_in_box=ratio((empty & hit).sum(),hit.sum()),
                           depth_reduction=ratio(removed[:,k].sum(),lengths[~empty].sum()),
                           **compare(keep,gt,volume))
                row.update(candidates=int((hit & ~empty).sum()),
                           carve_ms=(carved-start)*1000, depth_ms=(finished-carved)*1000)
                if extra_gt is not None:
                    strict = volume > extra_gt
                    row["fn_strict"] = int(np.count_nonzero(strict & ~keep))
                    row["error_strict"] = ratio(row["fn_strict"],np.count_nonzero(strict))
                if args.save_masks:
                    folder = out/case/f"v{views}_r{res}_eps{args.thresholds[k]}"
                    for name, arr in [("ray_mask",keep),("false_negative",gt & ~keep),
                                      ("false_positive",~gt & keep)]:
                        save_mask(folder,name,arr,ref)
                yield row
            del common, rays, removed, minimum, lengths


def show(row, label):
    print(f"{label} V={row['views']} R={row['resolution']} eps={row['threshold']} " +
          " ".join(f"{k}={v:.7g}" for k,v in list(row.items())[6:]), flush=True)


def write_row(file, row):
    writer = csv.DictWriter(file, fieldnames=list(row))
    if not file.tell():
        writer.writeheader()
    writer.writerow(row)
    file.flush()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["train","val","test"], default="val")
    p.add_argument("--datadir", type=Path, default=ROOT/"dataset/dental/syn_data")
    p.add_argument("--views", type=int, nargs="+", default=[5,10,20])
    p.add_argument("--resolution", type=int, nargs="+", default=[256])
    p.add_argument("--pool", choices=["max","min","mean","sample"], default="max")
    p.add_argument("--thresholds","--threshold", type=float, nargs="+", default=[0,0.0001,0.001,0.005,0.01])
    p.add_argument("--gt-threshold", type=float, default=0)
    p.add_argument("--limit", type=int)
    p.add_argument("--save-masks", action="store_true")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if any(x<0 or not np.isfinite(x) for x in [*args.thresholds,args.gt_threshold]):
        p.error("thresholds must be finite and nonnegative")
    if args.limit is not None and args.limit < 1:
        p.error("limit must be positive")
    args.thresholds = sorted(set(args.thresholds))
    args.views = sorted(set(args.views))
    args.resolution = sorted(set(args.resolution))
    cases = json.loads((ROOT/"data/dataset_split/dental_split.json").read_text())[args.split][:args.limit]
    dll = load_dda()
    out = args.output or Path(__file__).resolve().parent/"runs"/(args.split+"_"+datetime.now().strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True, exist_ok=False)
    print(out, flush=True)
    (out/"args.json").write_text(json.dumps(dict(vars(args),cases=cases),default=str,indent=2))
    groups = {}
    with (out/"cases.csv").open("w",newline="") as f:
        for case in cases:
            for row in evaluate(args,dll,case,out):
                show(row,case)
                write_row(f,row)
                groups.setdefault((row["views"],row["resolution"],row["threshold"]),[]).append(row)
    with (out/"summary.csv").open("w",newline="") as f:
        for rows in groups.values():
            for name, func in [("mean",np.mean),("variance",np.var)]:
                result = dict(list(rows[0].items())[:6])
                result["case"] = name
                result["patients"] = len(rows)
                for key in list(rows[0])[6:]:
                    values = np.array([r[key] for r in rows], dtype=float)
                    valid = values[np.isfinite(values)]
                    result[key] = func(valid) if valid.size else float("nan")
                show(result,name)
                write_row(f,result)


if __name__ == "__main__":
    main()
