"""Physical XYZ coordinates (mm), ZYX tensors, peak amplitude in normalized mu."""
import math
import json
import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from skimage.metrics import structural_similarity

MASS = (2 * math.pi) ** 1.5


def read_gt(folder, device, data_range):
    meta = json.loads((folder / "transforms.json").read_text())
    size = meta["volume_phy"]
    vol = sitk.GetArrayFromImage(sitk.ReadImage(str(folder / "gt_volume.nii.gz")))
    if vol.shape != (256,)*3 or not np.isfinite(vol).all() or not np.allclose(size, size[0]):
        raise ValueError(f"Expected finite cubic Dental GT in {folder}")
    x = torch.as_tensor(vol, device=device, dtype=torch.float32).clamp_min(0) / data_range
    return {n: F.avg_pool3d(x[None,None], 256//n)[0,0] for n in (32,64)}, float(size[0])


def rotation(q):
    w,x,y,z = F.normalize(q, dim=-1).unbind(-1)
    return torch.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), -1).reshape(*q.shape[:-1],3,3)


def values(g, delta):
    local = (delta @ rotation(g[...,6:10])) / g[...,None,3:6]
    return g[...,10,None] * torch.exp(-0.5 * local.square().sum(-1))


def mass(g):
    return MASS * g[...,3:6].prod(-1) * g[...,10]


def lattice(n, device):
    v = torch.arange(n, device=device)
    return torch.cartesian_prod(v,v,v)


def voxelize(g, n, side, chunk=1024):
    """Local scatter, conservative 3-sigma boxes. Bucket by support for bounded memory."""
    step = side/n
    result = g.new_zeros(n**3)
    radii = (3*g[:,3:6].detach().amax(1)/step).ceil().long().clamp(1,n)
    for r in radii.unique().tolist():
        idx = (radii == r).nonzero().flatten()
        offsets = lattice(2*r+1,g.device)-r

        def render(group, offsets=offsets):
            p = (group[:,:3]/step + n/2 - 0.5)[:,None]
            ijk = p.detach().round().long() + offsets
            inside = ((ijk >= 0) & (ijk < n)).all(-1)
            x,y,z = ijk.unbind(-1)
            index = ((z*n+y)*n+x).clamp(0,n**3-1)
            val = values(group, (ijk-p)*step)
            return group.new_zeros(n**3).scatter_add_(0,index.flatten(),(val*inside).flatten())

        for part in idx.split(min(chunk,max(1, 500000//len(offsets)))):
            group = g[part]
            result = result + (checkpoint(render,group,use_reentrant=False) if g.requires_grad else render(group))
    return result.view(n,n,n)


def gradient_error(a,b):
    return sum((a-b).diff(dim=i).abs().mean() for i in (-3,-2,-1))/3


def metrics(pred,gt):
    a,b = [x.detach().cpu().numpy() for x in (pred,gt)]
    if not np.isfinite(a).all():
        raise FloatingPointError("nonfinite volume")
    err = np.abs(a-b)
    mask = b >= 0.5
    return dict(psnr=float(-10*np.log10(max(float((err**2).mean()),1e-15))),
                ssim=float(structural_similarity(b,a,data_range=1.0)),
                mae=float(err.mean()), high_mae=float(err[mask].mean()) if mask.any() else None,
                gradient=float(gradient_error(pred,gt)), mass_error=float(abs(a.sum()-b.sum())/max(b.sum(),1e-9)))


def fit(gt, side, args):
    count = args.count
    device = gt[32].device
    k = math.ceil(count**(1/3)-1e-9)
    step = side/k
    xyz = lattice(k, device)
    if len(xyz)>count:
        xyz = xyz[torch.randperm(len(xyz),device=device)[:count]]
    start = (xyz.float()+0.5)*step-side/2
    offsets = torch.zeros_like(start, requires_grad=True)
    log_s = torch.zeros_like(start, requires_grad=True)
    q = torch.zeros(count,4,device=device)
    q[:,0] = 1
    q.requires_grad_()
    sigma = args.sigma*step
    sample = F.grid_sample(gt[32][None,None], (start*2/side).view(1,1,1,-1,3),
                           padding_mode="border",align_corners=False).flatten()
    amp = (sample * side**3 / (count*MASS*sigma**3)).clamp_min(1e-4).log().requires_grad_()
    opt = torch.optim.Adam([offsets,log_s,q,amp],lr=args.lr)

    def cloud(stage):
        shift = log_s
        if args.shape == "iso" or stage == 0:
            shift = shift.mean(-1,keepdim=True).expand_as(shift)
        elif args.shape == "axial":
            shift = torch.cat((shift[:,:2].mean(-1,keepdim=True).expand(-1,2),shift[:,2:]),1)
        s = sigma*shift.clamp(-2,0.7).exp()
        quat = F.normalize(q,dim=1)
        return torch.cat((start+offsets.tanh()*step,s,quat,amp.clamp(-16,3).exp()[:,None]),1)

    for n,steps in zip((32,64),args.steps):
        if not steps:
            continue
        for it in range(steps):
            stage = 0 if n==32 else (1 if it<steps//3 else 2)
            g = cloud(stage)
            pred = voxelize(g,n,side,args.chunk)
            loss = (pred-gt[n]).abs().mean()+args.grad*gradient_error(pred,gt[n])
            if args.shape=="bounded":
                s = g[:,3:6]
                loss = loss + args.shape_weight * F.relu(s.amax(-1)/s.amin(-1)-args.ratio).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if stage<2 or args.shape in ("iso","axis"):
                q.grad = None
            torch.nn.utils.clip_grad_norm_([offsets,log_s,q,amp],1.,error_if_nonfinite=True)
            opt.step()
        yield n,cloud(stage).detach()

