"""Actual shapes, detector geometry, stride lattice and gradient checks."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
from pyhocon import ConfigFactory

from models.render import angle2vec, get_pixel00_center
from models.ResEncoder import ResEncoder
from .encoder import NativeWaveletEncoder
from .geometry import feature_sample_grid, project_detector_pixels


def make_encoder(variant=1):
    cfg = ConfigFactory.parse_file('conf/train_wavelet_native.conf')
    cfg.put('model.encoder.q_variant', variant)
    return NativeWaveletEncoder(cfg['model.encoder'], cfg['model.native_wavelet'])


def make_poses():
    return torch.tensor([angle2vec(a, 0, [0, 0, 0], 700, 500, 0.4, 0.6)
                         for a in (0.0, 1.1)], dtype=torch.float32)


class NativeEncoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_native_coefficients_and_exact_default_shapes(self):
        encoder = make_encoder().eval()
        raw = torch.randn(1, 1, 512, 512)
        # No interpolate call is allowed in the preprocessing path.
        with patch('torch.nn.functional.interpolate', side_effect=AssertionError('Unexpected resize')):
            bands = encoder.preprocess_projections(raw)
        low, high = encoder.native_dwt(raw)
        torch.testing.assert_close(bands, torch.cat([low, high[0].flatten(1, 2)], dim=1), rtol=0, atol=0)
        with torch.no_grad():
            encoder(bands, make_poses()[:1])
        self.assertEqual([tuple(x.shape[1:]) for x in encoder.latent_list],
                         [(16, 259, 259), (16, 259, 259), (32, 259, 259),
                          (64, 130, 130), (128, 65, 65)])
        self.assertEqual(encoder.origin_yx, (-2.5, -2.5))
        self.assertEqual(encoder.image_shape.tolist(), [512, 512])
        self.assertEqual(encoder.feature_strides, [1, 1, 1, 2, 4])
        self.assertEqual(encoder.model.layer2[0].conv1.stride, (1, 1))
        self.assertEqual(encoder.model.layer2[0].downsample[0].stride, (1, 1))

    def test_world_projection_round_trip_and_original_fov(self):
        poses = make_poses()
        for hw in ((512, 512), (511, 384)):
            h, w = hw
            for pose in poses:
                p00 = get_pixel00_center(pose[None, 3:6], pose[None, 6:9], pose[None, 9:12], h, w)[0]
                u0, v0 = w * 0.31, h * 0.67
                detector_point = p00 + u0 * pose[6:9] + v0 * pose[9:12]
                point = pose[:3] + 0.7 * (detector_point - pose[:3])
                u, v, valid, _, _ = project_detector_pixels(point[None], pose[None], hw)
                self.assertAlmostEqual(u.item(), u0, places=3)
                self.assertAlmostEqual(v.item(), v0, places=3)
                self.assertTrue(valid.item())

    def test_coordinate_ramps_match_at_all_scales(self):
        encoder = make_encoder().eval()
        encoder.preprocess_projections(torch.zeros(2, 1, 512, 512))
        encoder.poses = make_poses()
        encoder.num_view = 2
        # Encode ORIGINAL detector u/v as affine ramps in every feature lattice.
        encoder.latent_list = []
        shapes = [259, 259, 259, 130, 65]
        for size, stride in zip(shapes, encoder.feature_strides):
            yy, xx = torch.meshgrid(torch.arange(size), torch.arange(size), indexing='ij')
            ramp = torch.stack([2 * stride * xx - 2.5, 2 * stride * yy - 2.5]).float()
            encoder.latent_list.append(ramp[None].repeat(2, 1, 1, 1))
        points = torch.tensor([[0., 0., 0.], [10., -5., 7.], [-8., 4., -9.]])
        u, v, _, _, _ = project_detector_pixels(points, encoder.poses, (512, 512))
        actual, geometry = encoder.queryfeature(points, return_geometry=True, include_depth=True)
        for stage in range(5):
            torch.testing.assert_close(actual[:, 2 * stage], u, rtol=1e-5, atol=1e-4)
            torch.testing.assert_close(actual[:, 2 * stage + 1], v, rtol=1e-5, atol=1e-4)
        torch.testing.assert_close(geometry[:, 0], 2 * u / 511 - 1)
        self.assertEqual(geometry.shape, (2, 5, 3))

    def test_padding_is_not_extra_detector_fov(self):
        encoder = make_encoder().eval()
        encoder.preprocess_projections(torch.zeros(1, 1, 512, 512))
        pose = make_poses()[:1]
        p00 = get_pixel00_center(pose[:, 3:6], pose[:, 6:9], pose[:, 9:12], 512, 512)
        # u=-1 is inside padded coefficient support but outside the REAL detector.
        detector = p00 - pose[:, 6:9] + 256 * pose[:, 9:12]
        point = pose[:, :3] + 0.7 * (detector - pose[:, :3])
        encoder.poses = pose
        encoder.latent_list = [torch.ones(1, 1, n, n) for n in (259, 259, 259, 130, 65)]
        self.assertEqual(encoder.queryfeature(point).abs().sum().item(), 0)

    def test_non_square_odd_input_and_qvariant_backward(self):
        encoder = make_encoder(3).train()
        raw = torch.randn(2, 1, 65, 80)
        bands = encoder.preprocess_projections(raw)
        encoder(bands, make_poses())
        feature = encoder.queryfeature(torch.tensor([[0., 0., 0.], [1., 2., 3.]]))
        self.assertEqual(feature.shape, (2, 256, 2))
        feature.square().mean().backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in encoder.parameters()))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in encoder.parameters() if p.grad is not None))

    def test_existing_encoder_weights_keep_matching_names(self):
        cfg = ConfigFactory.parse_file('conf/train.conf')['model.encoder']
        old = ResEncoder(cfg)
        native = make_encoder()
        result = native.load_state_dict(old.state_dict(), strict=False)
        self.assertTrue(result.missing_keys)
        self.assertTrue(all(k.startswith('native_dwt.') for k in result.missing_keys))
        self.assertEqual(result.unexpected_keys, [])
        torch.testing.assert_close(native.model.layer2[0].conv1.weight, old.model.layer2[0].conv1.weight)

    def test_config_cli_does_not_overwrite_native_preset(self):
        from types import SimpleNamespace
        from argparse import ArgumentParser
        from .config import configure_native_encoder
        cfg = ConfigFactory.parse_file('conf/train_wavelet_native.conf')
        args = SimpleNamespace(encoder_arch=None, wavelet_transform_module_name='sample', encoder_qtail_layers=None)
        configure_native_encoder(args, cfg, ArgumentParser())
        self.assertEqual(cfg['model.encoder.arch'], 'native_wavelet')
        args.encoder_arch = 'standard'
        configure_native_encoder(args, cfg, ArgumentParser())
        self.assertEqual(cfg['model.encoder.arch'], 'standard')

    def test_warm_start_does_not_override_preset_filters(self):
        from submodel.vqae_fusion.weights import load_matching_main_weights
        net = nn.Module()
        net.encoder = make_encoder()
        before = net.encoder.native_dwt.h0_col.clone()
        incoming = net.state_dict()
        incoming['encoder.native_dwt.h0_col'] = torch.full_like(before, 99)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'old_main.pth'
            torch.save({'G_render': incoming}, path)
            report = load_matching_main_weights(net, path)
        self.assertIn('encoder.native_dwt.h0_col', report['skipped'])
        torch.testing.assert_close(net.encoder.native_dwt.h0_col, before, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
