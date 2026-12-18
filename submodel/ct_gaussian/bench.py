import math
import time
import torch
from .backends import render,reference


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def bench(gt, g, repeats, write):
    n = len(gt)
    # Reference gradients are computed in chunks so the dense graph fits.
    with torch.no_grad():
        target = reference(g,n)
        probe = 2*(target-gt)/gt.numel()
    grads = []
    for h in g.split(32):
        h = h.detach().requires_grad_()
        grads.append(torch.autograd.grad(reference(h,n),h,probe)[0])
    ref = torch.cat(grads)
    for name in ['vgs','r2','gr','dgr']:
        x = g.detach().requires_grad_()
        def run():
            x.grad = None
            t = sync()
            y = render(x,n,name)
            t1 = sync()
            y.backward(probe)
            return y.detach(), (t1-t)*1000,(sync()-t1)*1000
        run()
        x.grad = None
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        forward = backward = 0.
        for _ in range(repeats):
            y,ft,bt = run()
            forward += ft
            backward += bt
        peak = torch.cuda.max_memory_allocated()
        def rel(a,b):
            return float((a-b).norm()/b.norm().clamp_min(1e-12))
        row = dict(group=1,variant=name,count=len(g),resolution=n,forward_ms=forward/repeats,
            backward_ms=backward/repeats,peak_mib=peak/2**20,extra_mib=(peak-base)/2**20,
            output_rel=rel(y,target),max_abs=float((y-target).abs().max()))
        native = torch.zeros_like(target)
        native_grads = []
        radius = math.ceil(5*float(g[:,3:6].max()))
        for h in g.split(32):
            h = h.detach().requires_grad_()
            partial = reference(h,n,name,radius)
            native += partial.detach()
            native_grads.append(torch.autograd.grad(partial,h,probe)[0])
        matched = torch.cat(native_grads)
        row['matched_output_rel'] = rel(y,native)
        for key,sl in zip(['xyz','scale','rotation','density'],[slice(3),slice(3,6),slice(6,10),slice(10,11)]):
            row[key+'_rel'] = rel(x.grad[:,sl],ref[:,sl])
            row['matched_'+key+'_rel'] = rel(x.grad[:,sl],matched[:,sl])
        row['matched_grad_max'] = max(row['matched_'+key+'_rel'] for key in ('xyz','scale','rotation','density'))
        if row['matched_grad_max']>1e-3 or row['matched_output_rel']>1e-4:
            row['status']='check'
        write(row)

