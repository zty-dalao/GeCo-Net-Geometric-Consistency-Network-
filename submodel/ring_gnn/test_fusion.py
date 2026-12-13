"""Shape, gradient and input-permutation checks for 5/10/20 views."""

import unittest

import torch

from .fusion import RingGNNFusion


class RingGNNTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_view_counts_and_permutation(self):
        for views in (5, 10, 20):
            with self.subTest(views=views):
                model = RingGNNFusion(hidden_channels=32)
                latent = torch.randn(views, 256, 7, requires_grad=True)
                geo = torch.randn(views, 5, 7)
                geo[:, :2].clamp_(-1, 1)
                theta = torch.arange(views).float() * (2 * torch.pi / views)
                source = torch.stack((theta.cos(), theta.sin(),
                                      torch.zeros_like(theta)), dim=1) * 500
                points = torch.randn(7, 3)
                final_map = torch.randn(views, 128, 4, 4, requires_grad=True)
                context = model.encode_context(final_map)
                result = model(latent, geo, source, points, context)
                self.assertEqual(tuple(result.shape), (256, 7))
                permutation = torch.randperm(views)
                reordered = model(latent[permutation], geo[permutation],
                                  source[permutation], points, context[permutation])
                torch.testing.assert_close(result, reordered, atol=2e-5, rtol=2e-5)
                result.square().mean().backward()
                self.assertTrue(torch.isfinite(latent.grad).all())
                self.assertIsNotNone(final_map.grad)
                self.assertGreater(final_map.grad.abs().sum().item(), 0)
                self.assertIsNotNone(model.message[0][-1].weight.grad)

    def test_outside_detector_has_no_feature(self):
        model = RingGNNFusion(hidden_channels=16)
        latent = torch.randn(5, 256, 3)
        geo = torch.zeros(5, 5, 3)
        geo[:, 0, :] = 2.0
        theta = torch.arange(5).float() * (2 * torch.pi / 5)
        source = torch.stack((theta.cos(), theta.sin(),
                              torch.zeros_like(theta)), dim=1) * 500
        context = model.encode_context(torch.randn(5, 128, 4, 4))
        output = model(latent, geo, source, torch.zeros(3, 3), context)
        torch.testing.assert_close(output, torch.zeros_like(output))


if __name__ == '__main__':
    unittest.main()
