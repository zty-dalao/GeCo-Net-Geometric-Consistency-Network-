"""Train, or reload a frozen checkpoint and evaluate whole patients."""
import argparse
import json
import csv
import time
from pathlib import Path
import numpy as np
import torch
from .merge import neighbors
from .gaussian import metrics,voxelize,lattice
from .model import GroupVQ,normalize,restore,objective
from .prepare import sync


class Case:
    def __init__(self,path,k):
        self.name = path.stem
        with np.load(path) as f:
            self.side = float(f["side"])
            self.gt = torch.from_numpy(f["gt"])
            self.fine = torch.from_numpy(f["fine"])
            self.indices = torch.from_numpy(f["children"])
            self.parent = torch.from_numpy(f[f"level{len([s for s in f.files if s.startswith('level')])}"])
            self.norm = float(f["data_range"])
        self.near = torch.from_numpy(neighbors(self.parent.numpy(),k))
        self.spec = (self.indices.size(1),self.norm,len(self.gt))

    def batch(self,ids,device):
        p = self.parent[ids].to(device)
        x = normalize(self.parent[self.near[ids]].to(device),p)
        y = normalize(self.fine[self.indices[ids]].to(device),p)
        return p,x,y


def read_split(a,split):
    paths = sorted((a.data/split).glob("*.npz"))
    if not paths:
        raise ValueError(f"no prepared cases for {split}")
    return [Case(path,a.k) for path in paths]


def batches(case,a,shuffle):
    n = len(case.parent)
    ids = torch.randperm(n) if shuffle else torch.arange(n)
    return ids.split(a.batch)


def append(path,row):
    header = not path.exists()
    with path.open("a",newline="") as f:
        w = csv.DictWriter(f,fieldnames=row)
        if header:
            w.writeheader()
        w.writerow(row)


def grid_for(a):
    return ((lattice(a.grid,a.device).float()+0.5)/a.grid-0.5)*6


@torch.no_grad()
def evaluate(model,cases,a,grid,epoch,folder):
    model.eval()
    counts = torch.zeros(a.codes,device=a.device)
    rows = []
    for case in cases:
        chunks = []
        override = None
        if a.intervention=="shuffle":
            codes = []
            for ids in batches(case,a,False):
                x = case.batch(ids,a.device)[1]
                codes.append(model.vq(model.encoder(x).unsqueeze(-1)).quantized.squeeze(-1))
            override = torch.cat(codes)[torch.randperm(len(case.parent),device=a.device)]
        err = chamfer = local = 0.
        start = sync(a.device)
        for ids in batches(case,a,False):
            p,x,y = case.batch(ids,a.device)
            decoded,info = model(x)
            if info and a.intervention!="normal":
                z = info.quantized.squeeze(-1)
                if override is not None:
                    z = override[ids.to(a.device)]
                elif a.intervention=="zero":
                    z = torch.zeros_like(z)
                elif a.intervention=="mean":
                    z = model.vq.codebook.mean(0).expand_as(z)
                elif a.intervention=="continuous":
                    z = model.encoder(x)
                decoded = model.decoder(z)
            if info:
                counts += torch.bincount(info.indices.flatten(),minlength=a.codes)
                err += info.quant_error * len(ids)
            loss,cd = objective(decoded,y,grid,a.grad,a.cd)
            local += loss*len(ids)
            chamfer += cd*len(ids)
            chunks.append(restore(decoded,p).flatten(0,1))
        cloud = torch.cat(chunks)
        gt = case.gt.to(a.device)
        volume = voxelize(cloud,len(gt),case.side)
        ms = (sync(a.device)-start)*1000
        row = dict(epoch=epoch,patient=case.name,**metrics(volume,gt),
                   local_loss=float(local/len(case.parent)),chamfer=float(chamfer/len(case.parent)),
                   relative_vq_error=float(err/len(case.parent)),eval_ms=ms)
        for name,g in (("parent",case.parent),("fine",case.fine)):
            ref = metrics(voxelize(g.to(a.device),len(gt),case.side),gt)
            row[name+"_psnr"],row[name+"_ssim"] = ref["psnr"],ref["ssim"]
        append(folder/"patients.csv",row)
        rows.append(row)
    summary = {k:float(np.mean([r[k] for r in rows if r[k] is not None]))
               for k in rows[0] if k!="patient" and any(r[k] is not None for r in rows)}
    if model.vq:
        prob = counts/counts.sum()
        summary.update(usage=float((counts>0).float().mean()),
                       perplexity=float((-(prob*prob.clamp_min(1e-12).log()).sum()).exp()))
    print(json.dumps(summary,allow_nan=False),flush=True)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--eval",type=Path,help="frozen .pt checkpoint")
    p.add_argument("--split",choices=["val","test"],default="val")
    p.add_argument("--intervention",choices=["normal","shuffle","mean","zero","continuous"],default="normal")
    p.add_argument("--mode",choices=["vq","ae"],default="vq")
    p.add_argument("--k",type=int,default=16)
    p.add_argument("--codes",type=int,default=1024)
    p.add_argument("--dim",type=int,default=64)
    p.add_argument("--grid",type=int,default=16)
    p.add_argument("--batch",type=int,default=128)
    p.add_argument("--warmup",type=int,default=3)
    p.add_argument("--encoder-lr-scale",type=float,default=0.02)
    p.add_argument("--epochs",type=int,default=30)
    p.add_argument("--grad",type=float,default=0.5)
    p.add_argument("--cd",type=float,default=0.01)
    p.add_argument("--lr",type=float,default=0.001)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--device",type=torch.device,default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    if not a.eval and a.split=="test":
        p.error("test is only available with --eval")
    if min(a.epochs,a.batch,a.dim,a.codes)<1 or a.grid<2 or a.k<0 or a.warmup<0:
        p.error("invalid size")
    torch.manual_seed(a.seed)
    if a.eval:
        state = torch.load(a.eval,map_location="cpu",weights_only=True)
        for key,value in state["config"].items():
            setattr(a,key,value)
    if a.intervention!="normal" and (not a.eval or a.mode!="vq"):
        p.error("interventions require --eval with a VQ checkpoint")
    val = read_split(a,a.split)
    train = [] if a.eval else read_split(a,"train")
    if len({c.name for c in train+val})!=len(train+val) or len({c.spec for c in train+val})!=1:
        raise ValueError("duplicate patient or incompatible normalization/resolution/child count")
    spec = val[0].spec
    if spec[0]<2:
        p.error("prepare with --levels >= 1 to train or evaluate")
    model = GroupVQ(a.dim,a.codes,spec[0],a.mode).to(a.device)
    grid = grid_for(a)
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/"args.json").write_text(json.dumps(vars(a),default=str,indent=2))
    if a.eval:
        if spec!=state["spec"] or set(state["patients"]) & {c.name for c in val}:
            raise ValueError("incompatible checkpoint or train patient in evaluation")
        model.load_state_dict(state["model"])
        model.requires_grad_(False)
        report = evaluate(model,val,a,grid,state["epoch"],a.out)
        append(a.out/"metrics.csv",report)
        return
    opt = torch.optim.Adam(model.parameters(),lr=a.lr)
    config = {k:getattr(a,k) for k in ("dim","codes","k","mode","grid","grad","cd")}
    if model.vq:
        # Train the continuous representation before K-means. No EMA updates here.
        for epoch in range(a.warmup):
            for case in train:
                for ids in batches(case,a,True):
                    _,x,y = case.batch(ids,a.device)
                    loss,_ = objective(model.decoder(model.encoder(x)),y,grid,a.grad,a.cd)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
            print("continuous warmup",epoch+1,float(loss.detach()),flush=True)
        opt = torch.optim.Adam([dict(params=model.encoder.parameters(),lr=a.lr*a.encoder_lr_scale),
                                dict(params=model.decoder.parameters(),lr=a.lr)])
        with torch.no_grad():
            samples = []
            for c in train:
                ids = torch.randperm(len(c.parent))[:max(1,4*a.codes//len(train))]
                samples.append(model.encoder(c.batch(ids,a.device)[1]))
            z = torch.cat(samples)
            if len(z)<a.codes:
                raise ValueError("more codes than initialization samples")
            model.vq._kmeans_init(z.unsqueeze(-1))
    best = -float("inf")
    for epoch in range(1,a.epochs+1):
        model.train()
        losses = []
        start = time.perf_counter()
        for j in torch.randperm(len(train)):
            case = train[j]
            for ids in batches(case,a,True):
                _,x,y = case.batch(ids,a.device)
                pred,info = model(x)
                loss,_ = objective(pred,y,grid,a.grad,a.cd)
                if info:
                    loss = loss+info.loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                losses.append(loss.detach())
        elapsed = sync(a.device)-start
        report = evaluate(model,val,a,grid,epoch,a.out)
        report.update(train_loss=float(torch.stack(losses).mean()),train_sec=elapsed)
        if a.device.type=="cuda":
            report["peak_mib"]=torch.cuda.max_memory_allocated(a.device)/2**20
        append(a.out/"metrics.csv",report)
        state = dict(config=config,spec=spec,epoch=epoch,model=model.state_dict(),
                     patients=[c.name for c in train],optimizer=opt.state_dict())
        torch.save(state,a.out/"ckpt_latest.pt")
        if report["psnr"]>best:
            best = report["psnr"]
            torch.save(state,a.out/"ckpt_best.pt")
            for key in ("encoder","decoder"):
                torch.save(getattr(model,key).state_dict(),a.out/(key+"_best.pt"))
            if model.vq:
                codes = model.vq.codebook.cpu()
                torch.save(codes,a.out/"codebook_best.pt")
                np.save(a.out/"codebook_best.npy",codes.numpy())
                np.save(a.out/"ema_count_best.npy",model.vq.ema_count.cpu().numpy())
            (a.out/"normalization.json").write_text(json.dumps(dict(data_range=spec[1],resolution=spec[2],
                children=spec[0],frame="XYZ mm centered, parent geometric mean scale, parent peak"),indent=2))


if __name__=="__main__":
    main()

