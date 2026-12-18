"""Fit one full Dental CT with VGS. Run as python -m submodel.vgs.train_dental, see README.md."""
import argparse
import csv
import json
import math
from itertools import product
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity

from .splat_to_volume import splat_to_volume


def seeds(gt, n, mode, residual=None):
    # Coordinates are continuous voxel indices in XYZ; tensors are ZYX.
    size = gt.shape[0]
    if residual is None:
        k = math.ceil(n**(1/3)-1e-9)
        t = (torch.arange(k, device=gt.device) + 0.5) * (size/k) - 0.5
        xyz = torch.cartesian_prod(t,t,t)
        if len(xyz) > n:
            xyz = xyz[torch.randperm(len(xyz),device=gt.device)[:n]]
        xyz = xyz.clamp(0,size-1)
        sigma = max(0.45, 0.6*size/k)
        target = gt
    else:
        # Sample without replacement by residual energy, retaining a small uniform floor.
        error = residual.abs() if mode=="intensity" else residual.clamp_min(0)
        weights = error.flatten().square()
        ids = torch.multinomial(weights+weights.mean()*0.01+1e-12, n, replacement=False)
        xyz = torch.stack((ids%size, ids//size%size, ids//(size*size)),1).float()
        sigma = 0.85
        target = error if mode=="additive" else gt
    value = F.grid_sample(target[None,None],(xyz*2/(size-1)-1).view(1,1,1,-1,3),
                          align_corners=True,padding_mode="border").reshape(-1,1)
    if mode=="additive" and residual is None:
        value *= size**3/(n*(2*math.pi)**1.5*sigma**3)
    # xyz, log(sigma), quaternion wxyz, log(amplitude) or opacity logit, CT intensity
    q = xyz.new_zeros(n,4)
    q[:,0] = 1
    alpha = value.clamp_min(1e-5).log() if mode=="additive" else torch.zeros_like(value)
    return torch.cat((xyz,torch.full_like(xyz,math.log(sigma)),q,alpha,value),1)


def params(raw, mode):
    xyz = raw[:,:3]
    scale = raw[:,3:6].exp()
    quat = F.normalize(raw[:,6:10],dim=1)
    alpha = raw[:,10].exp() if mode=="additive" else raw[:,10].sigmoid()
    return xyz,scale,quat,alpha,raw[:,11]


def volume(raw, gt, args, train=False):
    """Disjoint output tiles, overlapping Gaussian halos, one optimizer step per full CT."""
    size, b = len(gt),args.tile
    pred = torch.zeros_like(gt)
    centers = raw[:,:3].detach().floor()
    for z,y,x in product(range(0,size,b),repeat=3):
        lo = raw.new_tensor([x,y,z])
        hi = lo+b-1
        use = ((centers>=lo-args.radius)&(centers<=hi+args.radius)).all(1)
        ids = use.nonzero().flatten()
        if not len(ids):
            continue
        xyz,s,q,a,c = params(raw[ids],args.mode)
        tile = splat_to_volume(points=xyz,point_scales=s,point_rotations=q,
            point_opacities=a,point_intensities=c if args.mode=="intensity" else None,
            volume_shape=(b,b,b),grid_bounds=(lo,hi),working_grid_downscale_factor=1,
            render_mode="intensity" if args.mode=="intensity" else "density",
            linear_density=args.mode=="additive",batch_size=100,
            sparse_max_radius_vox=args.radius,sparse_support_cutoff=0.01,
            sparse_support_softness=0.15,render_min_sigma_vox=0.35)
        sl = np.s_[z:z+b,y:y+b,x:x+b]
        pred[sl] = tile.detach()
        if train:
            ((tile-gt[sl]).square().sum()/gt.numel()).backward()
    return pred


def run(folder,dest,args):
    src = sitk.ReadImage(str(folder/"gt_volume.nii.gz"))
    array = sitk.GetArrayFromImage(src).astype(np.float32)
    if array.shape!=(256,256,256) or not np.isfinite(array).all() or array.min()<0:
        raise ValueError("Expected a finite, nonnegative 256^3 Dental attenuation volume")
    gt = torch.from_numpy(array).to(args.device)/args.data_range
    dest.mkdir(parents=True,exist_ok=False)
    (dest/"args.json").write_text(json.dumps(dict(vars(args),patient=folder.name),indent=2,default=str))
    torch.manual_seed(args.seed)
    raw = seeds(gt,args.init_n_points,args.mode)
    stages = [args.init_n_points]
    while stages[-1]<args.final_n_points:
        stages.append(min(2*stages[-1],args.final_n_points))
    if args.iterations<len(stages):
        raise ValueError("need at least one iteration per growth stage")
    step = 0
    for stage,n in enumerate(stages):
        if stage:
            raw = torch.cat((raw.detach(),seeds(gt,n-len(raw),args.mode,gt-pred)))
        raw.requires_grad_()
        opt = torch.optim.Adam([raw],lr=args.lr)
        steps = args.iterations//len(stages)+(stage>=len(stages)-args.iterations%len(stages))
        for i in range(steps):
            opt.zero_grad(set_to_none=True)
            output = volume(raw,gt,args,True)
            torch.nn.utils.clip_grad_norm_([raw],1.0,error_if_nonfinite=True)
            opt.step()
            step += 1
            with torch.no_grad():
                raw[:,:3].clamp_(0,len(gt)-1)
                raw[:,3:6].clamp_(math.log(.35),math.log(32))
                raw[:,6:10] = F.normalize(raw[:,6:10],dim=1)
                raw[:,10].clamp_(-16,5)
                raw[:,11].clamp_(0,max(1.,float(array.max()/args.data_range)))
                if i==0 or step%args.log_every==0:
                    print(folder.name,step,"N",len(raw),"pre_step_mse",float((output-gt).square().mean()),flush=True)
        with torch.no_grad():
            pred = volume(raw,gt,args)
            if not torch.isfinite(pred).all():
                raise FloatingPointError("non-finite rendering")
            x = pred.cpu().numpy()
            ref = gt.cpu().numpy()
            mse = float(np.square(x-ref).mean())
            row = dict(step=step,count=len(raw),mse=mse,psnr=-10*math.log10(max(mse,1e-30)),
                       ssim=structural_similarity(ref,x,data_range=1.0),
                       mae_mu=float(np.abs(x-ref).mean())*args.data_range)
            with (dest/"metrics.csv").open("a",newline="") as f:
                writer = csv.DictWriter(f,fieldnames=row)
                if not stage:
                    writer.writeheader()
                writer.writerow(row)
            print(row,flush=True)
            xyz,s,q,a,c = params(raw,args.mode)
            save = dict(xyz_vox=xyz.cpu().numpy(),sigma_vox=s.cpu().numpy(),quat_wxyz=q.cpu().numpy(),
                        mode=args.mode,data_range=args.data_range,radius=args.radius,
                        spacing_xyz=src.GetSpacing(),origin_xyz=src.GetOrigin(),direction=src.GetDirection())
            if args.mode=="additive":
                save["peak_mu"] = a.cpu().numpy()*args.data_range
            else:
                save.update(opacity=a.cpu().numpy(),intensity_mu=c.cpu().numpy()*args.data_range)
            np.savez(dest/f"gaussians_{n}.npz",**save)
            img = sitk.GetImageFromArray(x*args.data_range)
            img.CopyInformation(src)
            sitk.WriteImage(img,str(dest/f"recon_{n}.nii.gz"))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[2],help="CBCT project directory")
    cases = p.add_mutually_exclusive_group(required=True)
    cases.add_argument("--case")
    cases.add_argument("--split",choices=["train","val","test"])
    p.add_argument("--limit",type=int)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--init_n_points",type=int,default=65536)
    p.add_argument("--final_n_points",type=int)
    p.add_argument("--iterations",type=int,default=300)
    p.add_argument("--mode",choices=["intensity","additive"],default="additive")
    p.add_argument("--lr",type=float,default=.02)
    p.add_argument("--tile",type=int,choices=[16,32,64,128,256],default=32)
    p.add_argument("--radius",type=int,default=10)
    p.add_argument("--log_every",type=int,default=10)
    p.add_argument("--data_range",type=float,default=.09009)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.final_n_points is None:
        args.final_n_points = args.init_n_points
    if not 0<args.init_n_points<=args.final_n_points<=256**3 or min(args.lr,args.log_every,args.radius,args.data_range,args.iterations)<=0:
        p.error("invalid count, learning rate, range, radius or iterations")
    ids = [args.case] if args.case else json.loads((args.root/"data/dataset_split/dental_split.json").read_text())[args.split]
    for case in ids[:args.limit]:
        run(args.root/"dataset/dental/syn_data"/case,args.out/case,args)


