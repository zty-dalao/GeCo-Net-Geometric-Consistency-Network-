import unittest
from types import SimpleNamespace
import numpy as np
import torch
from .gaussian import voxelize, mass, values
from .merge import groups, moments
from .model import normalize,restore,GroupDecoder


class GaussianTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        g = torch.randn(32,11)
        g[:,3:6] = torch.rand(32,3)+0.4
        g[:,6:10] = torch.nn.functional.normalize(g[:,6:10],dim=-1)
        g[:,10] = torch.rand(32)+0.01
        self.g = g

    def test_partition_moments(self):
        for method in ("nearest","attribute","field"):
            data = groups(self.g.numpy(),SimpleNamespace(levels=3,neighbors=4,merge=method))
            for parent,ids in zip(data["level3"],data["children"]):
                m,p,c = moments(data["fine"][ids])
                total,mean,cov = moments(parent[None])
                np.testing.assert_allclose(total,m.sum(),rtol=2e-6)
                np.testing.assert_allclose(mean[0],np.average(p,axis=0,weights=m),atol=1e-6)
                delta = p-mean
                np.testing.assert_allclose(cov[0],np.average(c+delta[:,:,None]*delta[:,None,:],
                                                           weights=m,axis=0),atol=2e-6)

    def test_frame_and_mass(self):
        p = self.g[:4]
        y = self.g.view(4,8,11)
        back = restore(normalize(y,p),p)
        torch.testing.assert_close(back[...,:6],y[...,:6])
        out = GroupDecoder(64,8)(torch.randn(4,64))
        torch.testing.assert_close(mass(restore(out,p)).sum(1),mass(p))

    def test_voxel_gradient(self):
        g = self.g[:3].double().requires_grad_()
        a = voxelize(g,5,4.,chunk=1)
        x = (torch.arange(5,dtype=g.dtype)-2)*0.8
        pts = torch.cartesian_prod(x,x,x).flip(-1)
        b = values(g,pts[None]-g[:,None,:3]).sum(0).view_as(a)
        torch.testing.assert_close(a,b)
        torch.testing.assert_close(torch.autograd.grad(a.sum(),g)[0],torch.autograd.grad(b.sum(),g)[0])


if __name__=="__main__":
    unittest.main()

