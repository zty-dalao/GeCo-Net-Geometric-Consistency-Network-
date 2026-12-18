"""Predict a parent's children in a centered, scale-normalized local frame."""
import torch
from torch import nn
import torch.nn.functional as F
from submodel.vqae.vq import VectorQuantizer
from .gaussian import values, gradient_error


def normalize(group,parent):
    p = parent[:,None]
    radius = p[...,3:6].prod(-1,keepdim=True).pow(1/3)
    q = group[...,6:10]
    q = torch.where(q[...,:1]<0,-q,q)
    return torch.cat(((group[...,:3]-p[...,:3])/radius,
                      group[...,3:6]/radius,q,group[...,10:]/p[...,10:]),-1)


def restore(local,parent):
    p = parent[:,None]
    radius = p[...,3:6].prod(-1,keepdim=True).pow(1/3)
    return torch.cat((p[...,:3]+radius*local[...,:3],radius*local[...,3:6],
                      local[...,6:10],local[...,10:]*p[...,10:]),-1)


class GroupEncoder(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(11,32),nn.GELU(),nn.Linear(32,64),
                                 nn.GELU(),nn.Linear(64,128),nn.GELU())
        self.head = nn.Sequential(nn.Linear(384,128),nn.GELU(),nn.Linear(128,dim))

    def forward(self,x):
        # Log compresses extreme density ratios near air.
        x = torch.cat((x[...,:10],x[...,10:].log().clamp(-10,10)),dim=-1)
        h = self.mlp(x)
        return F.layer_norm(self.head(torch.cat((h[:,0],h.amax(1),h.mean(1)),1)),(self.head[-1].out_features,))


class GroupDecoder(nn.Module):
    def __init__(self,dim,children):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim,128),nn.GELU(),nn.Linear(128,256),
                                 nn.GELU(),nn.Linear(256,children*11))
        self.child_count = children
        # Break the symmetry of the eight initially coincident child centers.
        if children == 8:
            with torch.no_grad():
                v = torch.tensor([-0.65,0.65])
                self.net[-1].bias.view(8,11)[:,:3].copy_(torch.cartesian_prod(v,v,v))

    def forward(self,z):
        y = self.net(z).reshape(len(z),self.child_count,11)
        pos = y[...,:3]
        s = (y[...,3:6]-0.5).clamp(-3,1).exp()
        q = F.normalize(y[...,6:10]+y.new_tensor([1,0,0,0]),dim=-1)
        # Conserve the parent integral exactly instead of penalizing mass drift.
        amp = y[...,10].softmax(1) / s.prod(-1)
        return torch.cat((pos,s,q,amp[...,None]),dim=-1)


class GroupVQ(nn.Module):
    def __init__(self,dim,codes,children,mode):
        super().__init__()
        self.encoder = GroupEncoder(dim)
        self.vq = VectorQuantizer(codes,dim) if mode=="vq" else None
        self.decoder = GroupDecoder(dim,children)

    def forward(self,x):
        z = self.encoder(x)
        info = self.vq(z.unsqueeze(-1)) if self.vq else None
        return self.decoder(info.quantized.squeeze(-1) if info else z),info


def local_field(g,grid):
    diff = grid[None,None]-g[:,:,None,:3]
    n = round(len(grid)**(1/3))
    return values(g,diff).sum(1).reshape(len(g),n,n,n)


def objective(pred,true,grid,grad,cd):
    a,b = local_field(pred,grid),local_field(true,grid)
    d = torch.cdist(pred[...,:3],true[...,:3]).square()
    chamfer = d.amin(1).mean()+d.amin(2).mean()
    return (a-b).abs().mean()+grad*gradient_error(a,b)+cd*chamfer, chamfer


