import unittest
import torch

from .fusion import GlobalGeometryFusion


class FusionTest(unittest.TestCase):
    @torch.no_grad()
    def test_weighted_sum(self):
        torch.manual_seed(12)
        latent = torch.randn(3, 8, 7)
        geometry = torch.rand(3, 5, 7)
        geometry[:, 0, 0] = 2  # all invalid
        geometry[1:, 1, 1] = 2  # only view 0
        maps = [torch.rand(3, 4, k, k) for k in (8, 4)]
        for mode in GlobalGeometryFusion.modes:
            with self.subTest(mode=mode):
                fusion = GlobalGeometryFusion(8, mode, rank=4)
                fusion.global_mlp[-1].weight.normal_(std=0.1)
                context = fusion.encode_context(maps)
                x = fusion.modulate(latent, context)
                joint = fusion.joint(torch.cat([x, fusion.geo(geometry)], 1))
                weights = fusion.score(joint).softmax(0)
                result = fusion(latent, geometry, context)
                torch.testing.assert_close(result[:, 0], torch.zeros(8))
                torch.testing.assert_close(result[:, 1], x[0, :, 1])
                torch.testing.assert_close(result[:, 2:], (weights * x).sum(0)[:, 2:])
                perm = [2, 0, 1]
                torch.testing.assert_close(result, fusion(latent[perm], geometry[perm], context[perm]))
                chunks = [fusion(a, b, context) for a, b in
                          zip(latent.split(3, -1), geometry.split(3, -1))]
                torch.testing.assert_close(result, torch.cat(chunks, -1))
