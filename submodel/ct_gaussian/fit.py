"""All trainable positions and scales live in native (256^3) voxel coordinates."""
import math
import torch
import torch.nn.functional as F
from .backends import render
from .bench import sync
from ..gaussian_codebook.gaussian import metrics,gradient_error


def sample(gt, count, method):
    n = len(gt)
    width = math.ceil(count**(1/3)-1e-8)
    if method == 'grid':
        t = (torch.arange(width,device=gt.device)+.5)*(n/width)-.5
        p = torch.cartesian_prod(t,t,t)
        if len(p)>count:
            p = p[torch.randperm(len(p),device=gt.device)[:count]]
    elif method == 'random':
        p = torch.rand(count,3,device=gt.device)*(n-1)
    else:
        def prob(v):
            return v/v.sum().clamp_min(1e-20) if v.sum()>0 else torch.full_like(v,1/v.numel())
        if method == 'density':
            weights = prob(gt)
        else:
            grad = prob(sum(x.square() for x in torch.gradient(gt)).sqrt())
            weights = grad if method=='gradient' else .2/gt.numel()+.4*prob(gt)+.4*grad
        ids = torch.multinomial(weights.flatten()+1.e-15,count,replacement=False)
        p = torch.stack((ids%n,ids//n%n,ids//n**2),1).float()
    value = F.grid_sample(gt[None,None],(p*2/(n-1)-1).view(1,1,1,-1,3),
                          align_corners=True).reshape(-1,1)
    sigma = .6*n/count**(1/3)
    peak = value*(n**3/(count*(2*math.pi)**1.5*sigma**3))
    q = p.new_zeros(count,4)
    q[:,0] = 1
    return torch.cat((p,torch.full_like(p,math.log(sigma)),q,peak.clamp_min(1e-5).log()),1)


def physical(raw,shape):
    p,logs,q,a = raw.split([3,3,4,1],1)
    if shape=='iso':
        logs = logs.mean(1,keepdim=True).expand_as(logs)
    if shape in ('iso','axis'):
        q = q.detach()
    return torch.cat((p,logs.exp(),F.normalize(q,dim=1),a.exp()),1)


@torch.no_grad()
def constrain(x,shape):
    x[:,:3].clamp_(0,255)
    s = x[:,3:6].clamp_(math.log(.5),math.log(16))
    if shape in ['ratio5','ratio10']:
        bound = math.log(int(shape[5:]))/2
        mid = (s.amax(1,keepdim=True)+s.amin(1,keepdim=True))/2
        s.copy_(torch.maximum(mid-bound,torch.minimum(mid+bound,s)))
    x[:,6:10] = F.normalize(x[:,6:10],dim=1)
    x[:,10].clamp_(-16,4)


def rescale(g,n):
    if n==256:
        return g
    # Approximate box averaging by a Gaussian of the same variance; preserve integral.
    p,s,q,a = g.split([3,3,4,1],1)
    f = 256/n
    smooth = (s.square()+(f*f-1)/12).sqrt()
    return torch.cat(((p+.5)/f-.5,smooth/f,q,a*(s/smooth).prod(1,keepdim=True)),1)


def fit(gt,args,count,shape,init,levels,grow=False):
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    start = sync()
    x = sample(gt,32768 if grow else count,init).requires_grad_()
    opt = torch.optim.Adam([x],lr=args.lr)
    init_sec = sync()-start
    losses = []
    if grow:
        levels = [256]*(count//32768).bit_length()
    for j,n in enumerate(levels):
        if grow and j:
            with torch.no_grad():
                residual = gt-render(physical(x,shape),256,'r2')
                extra = sample(residual.clamp_min(0),len(x),'density')
                # Locally seed finer kernels, then fit a nonnegative global gain
                # against the signed residual to avoid adding the same mass twice.
                extra[:,3:6] = math.log(.6*256/(2*len(x))**(1/3))
                delta = render(physical(extra,shape),256,'r2')
                gain = (delta*residual).sum()/delta.square().sum().clamp_min(1e-12)
                extra[:,10].add_(gain.clamp_min(1e-7).log()).clamp_(-16,4)
                x = torch.cat([x.detach(),extra]).requires_grad_()
                del residual,extra,delta
            opt = torch.optim.Adam([x],lr=args.lr)
        target = gt if n==256 else F.avg_pool3d(gt[None,None],256//n)[0,0]
        steps = args.steps//len(levels)+int(j>=len(levels)-args.steps%len(levels))
        for i in range(steps):
            opt.zero_grad(set_to_none=True)
            pred = render(rescale(physical(x,shape),n),n,'r2')
            loss = (pred-target).square().mean()
            if args.grad:
                loss = loss+args.grad*gradient_error(pred,target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([x],1.,error_if_nonfinite=True)
            opt.step()
            constrain(x,shape)
            if i==0 or (i+1)%25==0 or i==steps-1:
                losses.append([n,len(x),i+1,float(loss.detach())])
            del pred,loss
    train_sec = sync()-start-init_sec
    peak = torch.cuda.max_memory_allocated()/2**20
    with torch.no_grad():
        g = physical(x,shape)
        t = sync()
        out = render(g,256,'r2')
        ms = (sync()-t)*1000
        report = metrics(out,gt)
        report.update(init_sec=init_sec,train_sec=train_sec,peak_mib=peak,voxel_ms=ms,
                      axis_ratio_max=float((g[:,3:6].amax(1)/g[:,3:6].amin(1)).max()),
                      mae_mu=report['mae']*args.data_range)
        return g,out,report,losses

