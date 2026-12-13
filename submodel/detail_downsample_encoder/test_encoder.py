"""Small shape, coordinate and gradient checks for the aligned Encoder."""

import unittest

import numpy as np
import torch
from pyhocon import ConfigFactory

from models.render import angle2vec
from submodel.wavelet_preprocess.geometry import sampling_grid
from submodel.wavelet_preprocess.projection import ProjectionPreprocessor
from .encoder import DetailDownsampleEncoder


class DetailDownsampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_multiscale_pixel_centers(self):
        u = torch.tensor([[0., 256., 510.]])
        v = u.clone()
        for stride in (1, 2, 4, 8, 8):
            width = 512 // stride
            grid = sampling_grid(u, v, (width, width), (0., 0.),
                                 (1., 1.), stride)
            sampled_x = (grid[0, :, 0, 0] + 1) * (width - 1) / 2
            torch.testing.assert_close(sampled_x, u[0] / stride, atol=1e-5, rtol=0)

    def test_512_output_matches_original_last_scale(self):
        cfg = ConfigFactory.parse_file('conf/train.conf')['model.encoder']
        cfg['dim_in'] = 1
        encoder = DetailDownsampleEncoder(cfg).eval()
        encoder.set_projection_geometry(dict(detector_hw=(512, 512), image_hw=(512, 512),
                                             origin_yx=(0., 0.), pitch_yx=(1., 1.)))
        with torch.no_grad():
            encoder(torch.zeros(1, 1, 512, 512), torch.zeros(1, 12))
        self.assertEqual(
            [tuple(x.shape[1:]) for x in encoder.latent_list],
            [(16, 512, 512), (16, 256, 256), (32, 128, 128),
             (64, 64, 64), (128, 64, 64)],
        )

    def test_gray_and_wavelet_forward_backward(self):
        for name in ('none', 'sample'):
            with self.subTest(name=name):
                cfg = ConfigFactory.parse_file('conf/train.conf')['model.encoder']
                cfg['dim_in'] = 1 if name == 'none' else 4
                encoder = DetailDownsampleEncoder(cfg)
                prep = ProjectionPreprocessor(name=name, restore_resolution=True)
                image = torch.rand(2, 1, 64, 64)
                prepared, geometry = prep(image)
                encoder.set_projection_geometry(geometry)
                poses = torch.tensor(np.stack([
                    angle2vec(a, 0, [0, 0, 0], 700., 500., .438594, .438594)
                    for a in (0., 1.2)
                ]), dtype=torch.float32)
                encoder(prepared, poses)
                self.assertEqual(
                    [tuple(x.shape[1:]) for x in encoder.latent_list],
                    [(16, 64, 64), (16, 32, 32), (32, 16, 16),
                     (64, 8, 8), (128, 8, 8)],
                )
                self.assertEqual(encoder.model.layer4[0].conv1.stride, (1, 1))
                self.assertEqual(encoder.model.layer4[0].downsample[0].stride, (1, 1))
                feature, geo = encoder.queryfeature(torch.zeros(3, 3), True)
                self.assertEqual(tuple(feature.shape), (2, 256, 3))
                self.assertEqual(tuple(geo.shape), (2, 4, 3))
                self.assertTrue(torch.isfinite(feature).all())
                feature.square().mean().backward()
                self.assertIsNotNone(encoder.model.conv1.weight.grad)
                self.assertTrue(torch.isfinite(encoder.model.conv1.weight.grad).all())


if __name__ == '__main__':
    unittest.main()
