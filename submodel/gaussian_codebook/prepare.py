import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from .gaussian import read_gt,fit,voxelize,metrics
from .merge import groups,subsample,moments

ROOT = Path(__file__).resolve().parents[2]


def sync(device):
    if device.type=="cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def prepare(a):
    splits = json.loads((ROOT/"data/dataset_split/dental_split.json").read_text())
    names = [c for s in a.splits for c in splits[s][:a.limit]]
    if len(set(names))!=len(names):
        raise ValueError("duplicate patient")
    device = torch.device(a.device)
    torch.manual_seed(a.seed)
    a.out.mkdir(parents=True,exist_ok=True)
    for split in a.splits:
        folder = a.out/split
        folder.mkdir(exist_ok=True)
        for case in splits[split][:a.limit]:
            path = folder/(case+".npz")
            if path.exists() and not a.overwrite:
                raise FileExistsError(path)
            gt,side = read_gt(a.data/case,device,a.data_range)
            if device.type=="cuda":
                torch.cuda.reset_peak_memory_stats(device)
            log = {}
            def report(key,g,n):
                start = sync(device)
                v = voxelize(g,n,side,a.chunk)
                ms = (sync(device)-start)*1000
                log[key] = dict(metrics(v,gt[n]),count=len(g),voxel_ms=ms)
                print(case,key,len(g),f"PSNR={log[key]['psnr']:.3f} SSIM={log[key]['ssim']:.4f}",flush=True)
            generator = fit(gt,side,a)
            for n,steps in zip((32,64),a.steps):
                if not steps:
                    continue
                t = sync(device)
                _,g = next(generator)
                elapsed = sync(device)-t
                report(f"fit{n}",g,n)
                log[f"fit{n}"]["fit_sec"] = elapsed
            if device.type=="cuda":
                log["fit_peak_mib"]=torch.cuda.max_memory_allocated(device)/2**20
            del generator
            n = 64 if a.steps[1] else 32
            fine = g.cpu().numpy()
            t = time.perf_counter()
            data = groups(fine,a)
            log["merge_sec"] = time.perf_counter()-t
            for level in range(1,a.levels+1):
                key = f"level{level}"
                parent = data[key]
                ratio = moments(parent)[0].sum()/moments(fine)[0].sum()
                if not np.isclose(ratio,1,rtol=1e-5):
                    raise ValueError("mass changed during merge")
                report(key,torch.as_tensor(parent,device=device),n)
                log[key]["mass_ratio"]=float(ratio)
                for method in a.baselines:
                    base = subsample(fine,len(parent),method,a.seed)
                    report(key+"_"+method,torch.as_tensor(base,device=device),n)
            np.savez(path,**data,side=side,gt=gt[n].cpu().numpy(),data_range=a.data_range)
            path.with_suffix(".json").write_text(json.dumps(dict(config=vars(a),metrics=log),default=str,indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=ROOT/"dataset/dental/syn_data")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--splits",nargs="+",choices=["train","val","test"],default=["train","val"])
    p.add_argument("--limit",type=int)
    p.add_argument("--count",type=int,default=32768)
    p.add_argument("--levels",type=int,default=3)
    p.add_argument("--steps",type=int,nargs=2,default=[100,300])
    p.add_argument("--shape",choices=["iso","axis","axial","free","bounded"],default="bounded")
    p.add_argument("--ratio",type=float,default=5.)
    p.add_argument("--shape-weight",type=float,default=0.01)
    p.add_argument("--sigma",type=float,default=0.6)
    p.add_argument("--lr",type=float,default=0.025)
    p.add_argument("--grad",type=float,default=0.5)
    p.add_argument("--data-range",type=float,default=0.09009)
    p.add_argument("--chunk",type=int,default=1024)
    p.add_argument("--neighbors",type=int,default=16)
    p.add_argument("--merge",choices=["nearest","attribute","field"],default="attribute")
    p.add_argument("--baselines",nargs="*",choices=["random","fps"],default=[])
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--overwrite",action="store_true")
    a = p.parse_args()
    if (min(a.steps)<0 or not sum(a.steps) or a.levels<0 or a.count%2**a.levels or
        min(a.count,a.chunk,a.sigma,a.data_range,a.neighbors,a.lr)<=0 or a.ratio<1):
        p.error("invalid options, count must be divisible by 2**levels")
    prepare(a)


if __name__=="__main__":
    main()

