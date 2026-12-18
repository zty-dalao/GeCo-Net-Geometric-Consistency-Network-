"""JIT adapter for SadVoxel/3DGR-CT. Original checkout stays untouched."""
import functools
import os
from pathlib import Path
import torch


@functools.lru_cache(None)
def extension():
    from torch.utils.cpp_extension import load, get_default_build_root
    root = Path(os.environ.get('GR_ROOT', Path(__file__).resolve().parents[3]/'3DGR-CT'))
    source = root/'3DGR-CT/gs_utils/discretize_grid.cu'
    if not source.exists():
        source = root/'gs_utils/discretize_grid.cu'
    # Each thread owns its shared rows. A barrier inside the variable-length
    # work queue loop is unsafe for partial blocks and is not needed.
    src = source.read_text().replace('__syncthreads();', '')
    folder = Path(get_default_build_root())/'ct_gr_src'
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/'gr.cu'
    if not path.exists() or path.read_text()!=src:
        path.write_text(src)
    return load('ct_gr_cuda', [str(path)], extra_cuda_cflags=['-O3'])


class Intensity(torch.autograd.Function):
    @staticmethod
    def forward(ctx, p, grid, a, inv, extent):
        n = grid.shape[0]
        out = p.new_zeros(1,n,n,n)
        ctx.save_for_backward(p,grid,a,inv,extent,out)
        return extension().compute_intensity(p,grid,a,inv,extent,out)[0]

    @staticmethod
    def backward(ctx, grad):
        dp, da, di, _ = extension().compute_intensity_backward(
            grad.contiguous(), *ctx.saved_tensors)
        return dp, None, da, di, None

