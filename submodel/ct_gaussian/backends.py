"""XYZ voxel coordinates, integer voxel centers. All outputs are ZYX."""
import math
import torch
from torch.nn import functional as F
from ..gaussian_codebook.gaussian import rotation


def render(g, n, backend):
    p,s,q,a = (v.contiguous() for v in g.split([3,3,4,1],1))
    q = F.normalize(q,dim=1)
    if backend == 'r2':
        from xray_gaussian_rasterization_voxelization import GaussianVoxelizer, GaussianVoxelizationSettings
        settings = GaussianVoxelizationSettings(scale_modifier=1., nVoxel_x=n,nVoxel_y=n,nVoxel_z=n,
            sVoxel_x=float(n),sVoxel_y=float(n),sVoxel_z=float(n),
            center_x=0.,center_y=0.,center_z=0.,prefiltered=False,debug=False)
        vol,_ = GaussianVoxelizer(voxel_settings=settings)(
            means3D=p-(n-1)/2, opacities=a, scales=s, rotations=q, cov3D_precomp=None)
        return vol.permute(2,1,0).contiguous()
    # 5 sigma search boxes; VGS and DGR also use an ellipsoidal cutoff.
    radius = math.ceil(5*float(s.detach().max()))
    if backend == 'vgs':
        from ..vgs.splat_to_volume import splat_to_volume
        return splat_to_volume(p,s,q,a,volume_shape=(n,)*3,grid_bounds=(p.new_zeros(3),p.new_full((3,),n-1)),
            working_grid_downscale_factor=1,render_mode='density',linear_density=True,
            sparse_support_cutoff=math.exp(-12.5),sparse_support_softness=0.,
            sparse_max_radius_vox=radius,render_min_sigma_vox=0.,batch_size=100)
    r = rotation(q)
    inv = (r*s.reciprocal().square()[:,None,:]) @ r.transpose(1,2)
    if backend == 'gr':
        from .gr import Intensity
        # Original kernel uses 2*scalings for its box. inv determines actual shape.
        t = torch.arange(n,device=p.device,dtype=p.dtype)/n
        grid = torch.cartesian_prod(t,t,t).view(n,n,n,3)
        extent = torch.full_like(s,radius/(2*n))
        out = Intensity.apply(p/n,grid,a,inv*(n*n),extent)
        return out.permute(2,1,0).contiguous()
    if backend != 'dgr':
        raise ValueError(backend)
    # DGR-style discrete stencil with corrected center spacing and anisotropic covariance.
    t = torch.arange(-radius,radius+1,device=p.device)
    offsets = torch.cartesian_prod(t,t,t)
    out = p.new_zeros(n**3)
    for i in range(0,len(p),128):
        sl = slice(i,i+128)
        xyz = p[sl,None].detach().floor().long()+offsets
        d = xyz-p[sl,None]
        power = ((d@inv[sl])*d).sum(-1)
        valid = ((xyz>=0)&(xyz<n)).all(-1)&(power<=25)
        x,y,z = xyz[valid].unbind(-1)
        out.scatter_add_(0,(z*n+y)*n+x,(a[sl]*torch.exp(-.5*power))[valid])
    return out.view(n,n,n)


def reference(g,n,backend=None,radius=None):
    """Dense reference; optionally mirror native support without CUDA extensions."""
    t = torch.arange(n,device=g.device,dtype=g.dtype)
    grid = torch.cartesian_prod(t,t,t)
    def block(h):
        p = h[:,None,:3]
        sq = (((grid-p)@rotation(h[:,6:10])/h[:,None,3:6])**2).sum(-1)
        val = h[:,10,None]*torch.exp(-.5*sq)
        if backend == 'r2':
            # cuda_voxelizer/auxiliary.h getCube, 8^3 CUDA tiles.
            rad = (3*h[:,None,3:6].amax(-1,keepdim=True)).ceil()
            start = ((p+.5-rad)/8).floor()*8
            end = ((p+.5+rad+7)/8).floor()*8
            val = val*((grid>=start)&(grid<end)).all(-1)*(val>=1e-6)
        elif backend in ('dgr','vgs'):
            val = val*(sq<=25)
        elif backend=='gr':
            val = val*((grid-p.floor()).abs()<=radius).all(-1)
        return val.sum(0)
    return sum(block(h) for h in g.split(32)).view(n,n,n).permute(2,1,0).contiguous()

