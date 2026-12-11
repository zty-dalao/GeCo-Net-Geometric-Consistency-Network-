"""Check geometry, gradients and selection independently of the GPU smoke."""
import argparse
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from pyhocon import ConfigFactory

from models.render import angle2vec
from .encoder import EfficientViTB0Encoder, ARCHITECTURES
from .config import configure_efficientvit_encoder
from submodel.native_wavelet_encoder.config import configure_native_encoder


def make_encoder(arch):
    conf = ConfigFactory.parse_file('conf/train.conf')
    conf.put('model.encoder.arch', arch)
    return EfficientViTB0Encoder(conf['model.encoder'], conf['model.efficientvit'])


def poses():
    return torch.tensor(np.stack([angle2vec(a, 0, [0, 0, 0], 700., 500., .438594, .438594)
                                  for a in [0., 1.2]]), dtype=torch.float32)


class B0EncoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_multiscale_shapes_and_256_channels(self):
        expected = {
            'efficientvit_b0_resize': [(16,256,256),(16,128,128),(32,64,64),(64,32,32),(128,16,16)],
            'efficientvit_b0_native': [(16,130,130),(16,65,65),(32,33,33),(64,17,17),(128,9,9)],
        }
        for arch in ARCHITECTURES:
            with self.subTest(arch=arch), torch.no_grad():
                encoder = make_encoder(arch).eval()
                bands = encoder.preprocess_projections(torch.rand(2,1,512,512))
                encoder(bands, poses())
                self.assertEqual([tuple(x.shape[1:]) for x in encoder.latent_list], expected[arch])
                feature, geometry = encoder.queryfeature(torch.zeros(3,3), True, True)
                self.assertEqual(tuple(feature.shape), (2,256,3))
                self.assertEqual(tuple(geometry.shape), (2,5,3))
                self.assertTrue(torch.isfinite(feature).all())
                self.assertEqual(encoder.image_shape.tolist(), [512,512])
                # World origin projects at the center of the ORIGINAL detector.
                torch.testing.assert_close(geometry[:, :2], torch.zeros_like(geometry[:, :2]), atol=1e-6, rtol=0)

    def test_linear_ramp_sampling_matches_detector_coordinates(self):
        for arch in ARCHITECTURES:
            with self.subTest(arch=arch):
                encoder = make_encoder(arch).eval()
                encoder.preprocess_projections(torch.zeros(1,1,511,487))
                h, w, stride = 40, 48, 2
                col = encoder.origin_yx[1] + encoder.pitch_yx[1]*stride*torch.arange(w)
                row = encoder.origin_yx[0] + encoder.pitch_yx[0]*stride*torch.arange(h)
                ramp = col[None] + 2*row[:,None]
                u, v = torch.tensor([[45.2, 55.7]]), torch.tensor([[32.9, 36.4]])
                grid = encoder.sampling_grid(u, v, (h,w), stride)
                values = F.grid_sample(ramp[None,None], grid, align_corners=True)[0,0,:,0]
                torch.testing.assert_close(values, (u+2*v)[0], atol=3e-5, rtol=1e-6)

    def test_feature_gradient_reaches_adapter_backbone_and_raw_image(self):
        for arch in ARCHITECTURES:
            with self.subTest(arch=arch):
                torch.manual_seed(7)
                encoder = make_encoder(arch).eval()
                raw = torch.rand(2,1,97,113, requires_grad=True)
                encoder(encoder.preprocess_projections(raw), poses())
                feature = encoder.queryfeature(torch.rand(12,3)*4-2)
                feature.square().mean().backward()
                for grad in [raw.grad, encoder.adapt_stem.weight.grad,
                             encoder.backbone.input_stem.op_list[0].conv.weight.grad]:
                    self.assertIsNotNone(grad)
                    self.assertTrue(torch.isfinite(grad).all())
                    self.assertGreater(float(grad.abs().sum()), 0.)
                self.assertFalse(list(encoder.native_dwt.parameters()))

    def test_invalid_detector_points_are_zero_and_stale_queries_fail(self):
        encoder = make_encoder('efficientvit_b0_native').eval()
        with self.assertRaises(RuntimeError):
            encoder.queryfeature(torch.zeros(1,3))
        with torch.no_grad():
            encoder(encoder.preprocess_projections(torch.rand(2,1,128,128)), poses())
            value = encoder.queryfeature(torch.tensor([[0.,100000.,100000.]]))
            self.assertTrue((value == 0).all())
            encoder.preprocess_projections(torch.rand(2,1,128,128))
            with self.assertRaises(RuntimeError):
                encoder.queryfeature(torch.zeros(1,3))

    def test_preset_cli_selection_and_rejected_combinations(self):
        parser = argparse.ArgumentParser()
        for mode in ['resize','native']:
            conf = ConfigFactory.parse_file(f'conf/train_efficientvit_b0_{mode}.conf')
            args = SimpleNamespace(encoder_arch=None, wavelet_transform_module_name='sample',
                                   encoder_qvariant=1, encoder_qtail_layers=None)
            configure_native_encoder(args, conf, parser)
            configure_efficientvit_encoder(args, conf, parser)
            self.assertEqual(conf['model.encoder.arch'], f'efficientvit_b0_{mode}')
            for field, value in [('wavelet_transform_module_name','QWT'), ('encoder_qvariant',3),
                                 ('encoder_qtail_layers',['1'])]:
                bad = SimpleNamespace(**vars(args))
                setattr(bad, field, value)
                with self.assertRaises(SystemExit):
                    configure_efficientvit_encoder(bad, conf, parser)
        self.assertNotEqual(make_encoder(ARCHITECTURES[0]).native_config,
                            make_encoder(ARCHITECTURES[1]).native_config)


if __name__ == '__main__':
    unittest.main()
