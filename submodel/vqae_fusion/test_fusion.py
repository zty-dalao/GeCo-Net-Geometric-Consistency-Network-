"""Behavior checks: frozen state, STE, axes, old weights and checkpoint formats."""
import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

from models.SRGAN import generator
from submodel.spade_decoder import SPADEGenerator3d
from submodel.vqae.encoder import VolumeEncoder3D
from submodel.vqae.model import _DecoderConf
from submodel.vqae_fusion import FrozenVQResidualFusion
from submodel.vqae_fusion.weights import load_matching_main_weights


class TestFusion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        torch.manual_seed(123)
        self.encoder = VolumeEncoder3D(widths=(4, 8, 16), vq_dim=8)
        self.book = torch.randn(32, 8)
        self.path = self.root / 'best.pth'
        torch.save({'model': {'encoder.' + k: v for k, v in self.encoder.state_dict().items()},
                    'codebook': self.book, 'args': {'clamp_max': 0.09}}, self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def fusion(self, align=False, **extra):
        conf = dict(checkpoint=str(self.path), gt_align=align, after_block=2, chunk_size=17)
        conf.update(extra)
        return FrozenVQResidualFusion(conf, channels=16)

    def test_teacher_axis_alignment_and_unchanged_frozen_state(self):
        module = self.fusion(True).train()
        gt = torch.rand(16, 20, 24) * 0.09
        with torch.no_grad():
            z_gt = module.teacher_encoder((gt / module.teacher_scale)[None, None])
            expected = module.quantizer(z_gt).quantized.permute(0, 1, 4, 3, 2).contiguous()
        snapshot = {k: v.clone() for k, v in module.state_dict().items()
                    if k.startswith(('quantizer.', 'teacher_encoder.'))}
        module.prepare_teacher(gt)
        torch.testing.assert_close(module._target, expected)
        h = torch.randn(1, 16, 6, 5, 4, requires_grad=True)
        out = module(h)
        # Zero initialized return projection preserves the old reconstruction.
        torch.testing.assert_close(out, h, rtol=0, atol=0)
        loss = out.square().mean() + module.aux_losses['vq_align_loss']
        loss.backward()
        self.assertGreater(module.query.weight.grad.abs().sum().item(), 0)
        self.assertGreater(module.restore.weight.grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad is None for p in module.teacher_encoder.parameters()))
        for key, value in snapshot.items():
            torch.testing.assert_close(module.state_dict()[key], value, rtol=0, atol=0)
        self.assertIsNone(module._target)
        self.assertFalse(module.quantizer.training)
        self.assertFalse(module.teacher_encoder.training)

    def test_no_teacher_straight_through_and_no_ema_updates(self):
        module = self.fusion().train()
        self.assertIsNone(module.teacher_encoder)
        # Once the return mapping has learned, reconstruction gradients reach query.
        nn.init.normal_(module.restore.weight, std=0.1)
        snapshot = copy.deepcopy(module.quantizer.state_dict())
        opt = torch.optim.Adam((p for p in module.parameters() if p.requires_grad), lr=1e-3)
        for _ in range(3):
            h = torch.randn(1, 16, 3, 4, 5, requires_grad=True)
            opt.zero_grad()
            module(h).square().mean().backward()
            self.assertGreater(module.query.weight.grad.abs().sum().item(), 0)
            opt.step()
        for key, value in snapshot.items():
            torch.testing.assert_close(module.quantizer.state_dict()[key], value, rtol=0, atol=0)

    def test_teacher_never_runs_during_eval(self):
        module = self.fusion(True).eval()
        def fail(*unused):
            raise AssertionError('teacher called at inference')
        hook = module.teacher_encoder.register_forward_pre_hook(fail)
        module.prepare_teacher(torch.rand(16, 20, 24))
        module(torch.randn(1, 16, 6, 5, 4))
        self.assertEqual(module.aux_losses, {})
        self.assertIsNone(module._target)
        hook.remove()

    def test_teacher_missing_target_and_grid_mismatch_fail(self):
        module = self.fusion(True)
        with self.assertRaisesRegex(RuntimeError, 'prepare_teacher'):
            module(torch.rand(1, 16, 4, 4, 4))
        module.prepare_teacher(torch.rand(16, 20, 24))
        with self.assertRaisesRegex(ValueError, 'target'):
            module(torch.rand(1, 16, 4, 5, 6))

    def test_independent_encoder_and_numpy_or_tensor_codebooks(self):
        enc = self.root / 'encoder_xx.pth'
        torch.save(self.encoder.state_dict(), enc)
        for suffix in ('npy', 'pth'):
            path = self.root / ('book.' + suffix)
            if suffix == 'npy':
                np.save(path, self.book.numpy())
            else:
                torch.save(self.book, path)
            module = self.fusion(True, checkpoint=None, encoder_checkpoint=str(enc), codebook_path=str(path))
            torch.testing.assert_close(module.quantizer.codebook, self.book)
            module.prepare_teacher(torch.rand(16, 20, 24))
            module(torch.rand(1, 16, 6, 5, 4))

    def test_invalid_weights_fail_instead_of_random_initialization(self):
        with self.assertRaises(FileNotFoundError):
            self.fusion(checkpoint=str(self.root / 'missing.pth'))
        bad = self.root / 'bad.pth'
        torch.save(torch.tensor([[float('nan')]]), bad)
        with self.assertRaisesRegex(ValueError, 'non-finite'):
            self.fusion(codebook_path=str(bad))
        torch.save(torch.randn(32, 9), bad)
        with self.assertRaises(RuntimeError):
            self.fusion(True, codebook_path=str(bad))

    def test_standard_and_spade_preserve_old_output_and_insertion_site(self):
        cfg = _DecoderConf(scale=4, inplanes=16, res_blk_num=6, channel_reduce_factor=4,
                           activation='GELU', normalization='Batch', dropout=0.0,
                           spade_pattern='odd', spade_hidden=4)
        for cls in (generator, SPADEGenerator3d):
            decoder = cls(cfg).eval()
            fusion = self.fusion().eval()
            x = torch.randn(1, 16, 3, 4, 5)
            seen = []
            hook = fusion.register_forward_pre_hook(lambda mod, inp: seen.append(inp[0].shape))
            with torch.no_grad():
                reference = decoder(x)
                actual = decoder(x, feature_modifier=fusion, after_block=2)
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
            self.assertEqual(seen, [x.shape])
            hook.remove()

    def test_old_main_weights_and_new_checkpoint_are_portable(self):
        base = nn.Module()
        base.encoder = nn.Conv2d(4, 16, 3)
        base.decoder = nn.Conv3d(16, 16, 1)
        old_path = self.root / 'ckpt_latest'
        torch.save({'G_render': base.state_dict(), 'iter': 80}, old_path)
        augmented = copy.deepcopy(base)
        augmented.vq_fusion = self.fusion(True)
        report = load_matching_main_weights(augmented, old_path)
        self.assertTrue(report['missing'])
        self.assertTrue(all(k.startswith('vq_fusion.') for k in report['missing']))
        torch.testing.assert_close(augmented.decoder.weight, base.decoder.weight)
        merged = self.root / 'new_ckpt.pth'
        torch.save({'G_render': augmented.state_dict()}, merged)
        restored = self.fusion(True, checkpoint=str(merged))
        restored.load_state_dict(augmented.vq_fusion.state_dict(), strict=True)
        torch.testing.assert_close(restored.quantizer.codebook, self.book)
        torch.testing.assert_close(restored.teacher_scale, augmented.vq_fusion.teacher_scale)

    def test_constant_prediction_normalization_is_finite(self):
        from util.util_func import data_norm
        for value in (torch.ones(3, 4, 5), np.ones((3, 4, 5), dtype=np.float32)):
            actual = data_norm(value)
            self.assertTrue(np.isfinite(np.asarray(actual)).all())
            self.assertEqual(float(actual.max()), 0)
        value = torch.tensor([0.1, 0.2, 0.5])
        torch.testing.assert_close(data_norm(value), (value - value.min()) / (value.max() - value.min()),
                                   rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
