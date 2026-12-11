"""Independent projection/backbone/resize controls: shapes, geometry and gradients."""
import argparse
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from pyhocon import ConfigFactory

from models.render import angle2vec
from .encoder import EfficientViTB0Encoder
from .config import configure_efficientvit_encoder
from submodel.wavelet_preprocess.projection import ProjectionPreprocessor
from submodel.wavelet_preprocess.args import configure_projection
from submodel.native_wavelet_encoder.config import configure_native_encoder


def pipeline(name='sample', restore=True):
    cfg = ConfigFactory.parse_file('conf/train.conf')
    cfg.put('model.encoder.arch','efficientvit_b0')
    cfg.put('model.encoder.dim_in',1 if name=='none' else 4)
    return EfficientViTB0Encoder(cfg['model.encoder']), ProjectionPreprocessor(name,restore)


def poses():
    return torch.tensor(np.stack([angle2vec(a,0,[0,0,0],700.,500.,.438594,.438594)
                                  for a in [0.,1.2]]),dtype=torch.float32)


def encode(encoder, preprocessor, raw):
    prepared, geometry = preprocessor(raw)
    encoder.set_projection_geometry(geometry)
    encoder(prepared,poses())
    return prepared


def arguments(**kwargs):
    args = dict(encoder_arch='efficientvit_b0',wavelet_transform_module_name='sample',
                wavelet_restore_resolution=None,encoder_qvariant=1,encoder_qtail_layers=None)
    args.update(kwargs)
    return SimpleNamespace(**args)


class B0EncoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_raw_wavelet_resize_and_native_shapes(self):
        expected = [(16,256,256),(16,128,128),(32,64,64),(64,32,32),(128,16,16)]
        native = [(16,130,130),(16,65,65),(32,33,33),(64,17,17),(128,9,9)]
        for name, restore in [('none',False),('none',True),('sample',True),('sample',False)]:
            with self.subTest(name=name,restore=restore), torch.no_grad():
                enc, prep = pipeline(name,restore)
                enc.eval()
                raw = torch.rand(2,1,512,512)
                prepared = encode(enc,prep,raw)
                self.assertEqual([tuple(x.shape[1:]) for x in enc.latent_list],
                                 native if name=='sample' and not restore else expected)
                feature, geometry = enc.queryfeature(torch.zeros(3,3),True,True)
                self.assertEqual(tuple(feature.shape),(2,256,3))
                self.assertEqual(tuple(geometry.shape),(2,5,3))
                self.assertTrue(torch.isfinite(feature).all())
                self.assertEqual(enc.image_shape.tolist(),[512,512])
                torch.testing.assert_close(geometry[:,:2],torch.zeros_like(geometry[:,:2]),atol=1e-6,rtol=0)
                self.assertFalse(hasattr(enc,'native_dwt'))
                if name=='none':
                    self.assertIsNone(prep.native_dwt)
                    self.assertEqual(enc.backbone.input_stem.op_list[0].conv.in_channels,1)
                    torch.testing.assert_close(raw,prepared,atol=0,rtol=0)

    def test_linear_ramp_on_non_square_input(self):
        for name in ['none','sample','QWT']:
            for restore in [False,True]:
                with self.subTest(name=name,restore=restore):
                    enc,prep = pipeline(name,restore)
                    _,g = prep(torch.zeros(2,1,97,113))
                    enc.set_projection_geometry(g)
                    h,w,stride = 48,64,2
                    col = enc.origin_yx[1]+enc.pitch_yx[1]*stride*torch.arange(w)
                    row = enc.origin_yx[0]+enc.pitch_yx[0]*stride*torch.arange(h)
                    ramp = col[None]+2*row[:,None]
                    u,v = torch.tensor([[45.2,55.7]]),torch.tensor([[32.9,36.4]])
                    grid = enc.sampling_grid(u,v,(h,w),stride)
                    values = F.grid_sample(ramp[None,None],grid,align_corners=True)[0,0,:,0]
                    torch.testing.assert_close(values,(u+2*v)[0],atol=3e-5,rtol=1e-6)

    def test_gradient_reaches_backbone_adapter_and_raw_image(self):
        for name,restore in [('none',False),('sample',True),('sample',False)]:
            with self.subTest(name=name,restore=restore):
                torch.manual_seed(7)
                enc,prep = pipeline(name,restore)
                enc.eval()
                raw = torch.rand(2,1,97,113,requires_grad=True)
                encode(enc,prep,raw)
                enc.queryfeature(torch.rand(12,3)*4-2).square().mean().backward()
                for grad in [raw.grad,enc.adapt_stem.weight.grad,
                             enc.backbone.input_stem.op_list[0].conv.weight.grad]:
                    self.assertIsNotNone(grad)
                    self.assertTrue(torch.isfinite(grad).all())
                    self.assertGreater(float(grad.abs().sum()),0.)
                self.assertFalse(list(prep.parameters()))

    def test_invalid_fov_and_stale_features(self):
        enc,prep = pipeline('sample',False)
        enc.eval()
        with self.assertRaises(RuntimeError):
            enc.queryfeature(torch.zeros(1,3))
        with torch.no_grad():
            encode(enc,prep,torch.rand(2,1,128,128))
            value = enc.queryfeature(torch.tensor([[0.,100000.,100000.]]))
            self.assertTrue((value==0).all())
            _,g = prep(torch.rand(2,1,128,128))
            enc.set_projection_geometry(g)
            with self.assertRaises(RuntimeError):
                enc.queryfeature(torch.zeros(1,3))

    def test_three_flags_are_independent_and_aliases_can_be_overridden(self):
        parser = argparse.ArgumentParser()
        for name in ['none','sample','QWT']:
            for restore in [False,True]:
                cfg = ConfigFactory.parse_file('conf/train.conf')
                args = arguments(wavelet_transform_module_name=name,wavelet_restore_resolution=restore)
                configure_projection(args,cfg,parser)
                configure_native_encoder(args,cfg,parser)
                configure_efficientvit_encoder(args,cfg,parser)
                self.assertEqual(cfg['model.encoder.arch'],'efficientvit_b0')
                self.assertEqual(cfg['model.projection.restore_resolution'],restore)
                self.assertEqual(cfg['model.encoder.dim_in'],1 if name=='none' else 4)
        cfg = ConfigFactory.parse_file('conf/train.conf')
        args = arguments(encoder_arch='efficientvit_b0_native',wavelet_restore_resolution=True)
        configure_projection(args,cfg,parser)
        self.assertEqual(cfg['model.encoder.arch'],'efficientvit_b0')
        self.assertTrue(cfg['model.projection.restore_resolution'])
        with self.assertRaises(SystemExit):
            configure_efficientvit_encoder(arguments(encoder_qvariant=3),cfg,parser)

    def test_standard_encoder_can_also_take_raw_or_native_wavelets(self):
        from models.model import model
        for name,restore in [('none',True),('sample',False),('QWT',False)]:
            cfg = ConfigFactory.parse_file('conf/train.conf')
            configure_projection(arguments(encoder_arch='standard',wavelet_transform_module_name=name,
                                           wavelet_restore_resolution=restore),cfg,argparse.ArgumentParser())
            net = model(cfg['model'],'cpu').eval()
            with torch.no_grad():
                prepared = net.preprocess_projections(torch.rand(2,1,97,113))
                net.encoder(prepared,poses())
                value = net.encoder.queryfeature(torch.zeros(4,3))
                self.assertEqual(tuple(value.shape),(2,256,4))
                self.assertTrue(torch.isfinite(value).all())

    def test_default_standard_path_keeps_legacy_sampling_and_weights(self):
        from models.model import model
        from models.ResEncoder import ResEncoder
        from submodel.wavelet_preprocess.wavelet_process import real_value_wavelet_transformer
        cfg = ConfigFactory.parse_file('conf/train.conf')
        net = model(cfg['model'],'cpu').eval()
        legacy = ResEncoder(cfg['model.encoder']).eval()
        legacy.load_state_dict(net.encoder.state_dict(),strict=True)
        raw = torch.rand(2,1,97,113)
        with torch.no_grad():
            actual = net.preprocess_projections(raw)
            expected = real_value_wavelet_transformer(raw)
            torch.testing.assert_close(actual,expected,atol=0,rtol=0)
            net.encoder(actual,poses())
            legacy(expected,poses())
            torch.testing.assert_close(net.encoder.queryfeature(torch.zeros(4,3)),
                                       legacy.queryfeature(torch.zeros(4,3)),atol=0,rtol=0)
        self.assertIsNone(net.projection_preprocessor)
        self.assertEqual(net.native_encoder_config,{})

    def test_qwt_restored_matches_existing_adapter(self):
        from submodel.QWT.quave_to_real import QUAVEToRealChannels
        raw = torch.rand(2,1,97,113)
        prep = ProjectionPreprocessor('QWT',True)
        actual,g = prep(raw)
        expected = QUAVEToRealChannels(device='cpu')(raw)
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)


if __name__=='__main__':
    unittest.main()
