import unittest

import torch

from .decoder import shuffle3d, splat


class DecoderTest(unittest.TestCase):
    def test_subvoxel_order(self):
        data = torch.arange(16).reshape(1, 8, 2, 1, 1)
        out = shuffle3d(data)
        for i in range(8):
            self.assertTrue(torch.equal(out[:, 0, i//4::2, (i//2)%2::2, i%2::2], data[:, i]))

    def test_ray_messages(self):
        msg = torch.tensor([[[2.], [4.], [99.]]], requires_grad=True)
        uv = torch.tensor([[[0., 0.], [0., 0.], [1.2, 0.]]])
        plane = splat(msg, uv, (uv.abs() <= 1).all(-1), 2)
        torch.testing.assert_close(plane[:, 1], torch.full((1, 2, 2), 0.5))
        ray = plane[:, 0] / plane[:, 1]
        torch.testing.assert_close(ray, torch.full_like(ray, 3.))
        ray.mean().backward()
        torch.testing.assert_close(msg.grad, torch.tensor([[[0.5], [0.5], [0.]]]))
