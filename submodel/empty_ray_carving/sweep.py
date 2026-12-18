"""Reproduce the dental validation sweep. Only native data are used at 512."""
import argparse
import json
import csv
from pathlib import Path
from collections import defaultdict

import numpy as np

if __package__:
    from .analyze import ROOT, load_dda, evaluate, write_row
else:
    from analyze import ROOT, load_dda, evaluate, write_row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.datadir = ROOT / "dataset/dental/syn_data"
    args.gt_threshold = 0
    args.extra_gt = 1e-6
    args.views = [5,10,20]
    args.thresholds = [0,1e-6,1e-5,1e-4,1e-3]
    args.save_masks = False
    args.cases = json.loads((ROOT/"data/dataset_split/dental_split.json").read_text())["val"]
    args.configs = dict(native=[512],max=[64,128,256],mean=[64,128,256],
                        min=[64,128,256],sample=[64,128,256])
    out = args.output
    out.mkdir(parents=True,exist_ok=False)
    (out/"args.json").write_text(json.dumps(vars(args),default=str,indent=2))
    dll = load_dda()
    with (out/"cases.csv").open("w",newline="") as f:
        for label,res in args.configs.items():
            args.pool = "max" if label=="native" else label
            args.resolution = res
            for case in args.cases:
                for row in evaluate(args,dll,case,out,extra_gt=args.extra_gt):
                    row["pool"] = label
                    write_row(f,row)
                print(label,case,flush=True)
    summarize(out)


def summarize(out):
    groups = defaultdict(list)
    with (out/"cases.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            groups[row["pool"],row["resolution"],row["views"],row["threshold"]].append(row)
    assert len(groups)==195
    with (out/"summary.csv").open("w",newline="") as f:
        for key,rows in sorted(groups.items()):
            assert len(rows)==10
            for stat,fn in [("mean",np.mean),("variance",np.var)]:
                result = dict(list(rows[0].items())[:6])
                result.update(case=stat,patients=len(rows))
                for col in list(rows[0])[6:]:
                    values = np.asarray([r[col] for r in rows],float)
                    assert np.isfinite(values).all(), (key,col)
                    result[col] = fn(values)
                write_row(f,result)


if __name__ == "__main__":
    main()
