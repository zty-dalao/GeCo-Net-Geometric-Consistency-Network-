"""Run with python -m unittest submodel.vqae.test_repairs -v."""
import unittest
import torch
import json
import tempfile
from pathlib import Path
import numpy as np
from unittest.mock import patch
from .vq import VectorQuantizer
from .encoder import SubbandNorm, ResBlock3D
from .model import VQAutoEncoder
from .losses import SSIM3D


class QuantizerTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_channel_last_init(self):
        z = torch.stack([torch.full((2,2,2), 10.), torch.full((2,2,2), 100.)])[None]
        v = VectorQuantizer(2, 2, chunk_size=3)
        v(z)
        torch.testing.assert_close(v.codebook, torch.tensor([[10.,100.],[10.,100.]]))

    def test_chunked_lookup_and_batch_layout(self):
        v = VectorQuantizer(7, 3, chunk_size=3)
        v.initialized.fill_(True)
        v.eval()
        z = torch.randn(2,3,2,3,2, requires_grad=True)
        flat = z.movedim(1,-1).reshape(-1,3)
        expected = torch.cdist(flat, v.codebook).argmin(1)
        o = v(z)
        torch.testing.assert_close(o.indices.flatten(), expected)
        expected_q = v.codebook[expected].reshape(2,2,3,2,3).movedim(-1,1)
        torch.testing.assert_close(o.quantized, expected_q)
        o.quantized.sum().backward()
        torch.testing.assert_close(z.grad, torch.ones_like(z))

    def test_small_n_and_readonly_eval(self):
        v = VectorQuantizer(20, 3)
        with self.assertRaises(RuntimeError):
            v.eval()(torch.randn(1,3,2))
        v.train()(torch.randn(1,3,2))
        before = {k:t.clone() for k,t in v.named_buffers()}
        v.eval()(torch.randn(1,3,2))
        for k,t in v.named_buffers():
            self.assertTrue(torch.equal(t, before[k]), k)

    def test_nonfinite_is_atomic(self):
        v = VectorQuantizer(4, 3)
        v(torch.randn(1,3,4))
        before = {k:t.clone() for k,t in v.named_buffers()}
        bad = torch.randn(1,3,4)
        bad[0,0,0] = float('nan')
        with self.assertRaises(FloatingPointError):
            v(bad)
        for k,t in v.named_buffers():
            self.assertTrue(torch.equal(t, before[k]), k)

    def test_ema_matches_direct_sums(self):
        v = VectorQuantizer(4,3,decay=.5)
        v.ema_count.fill_(2)
        v.ema_weight.fill_(1)
        x = torch.randn(10,3)
        ids = torch.arange(10) % 4
        expected_counts = torch.ones(4) + torch.bincount(ids,minlength=4)*.5
        expected_weights = torch.full((4,3),.5) + torch.stack([x[ids==i].sum(0) for i in range(4)])*.5
        v._ema_update(x, ids)
        torch.testing.assert_close(v.codebook, expected_weights/expected_counts[:,None])

    def test_restart_mass_and_grace(self):
        v = VectorQuantizer(4,3,restart_grace=10,max_reset_fraction=.5)
        v.ema_count.copy_(torch.tensor([100.,100.,0.,0.]))
        self.assertEqual(v._restart_dead_codes(torch.randn(8,3)),0)
        v.code_age.fill_(10)
        self.assertEqual(v._restart_dead_codes(torch.randn(8,3)),2)
        self.assertEqual(int(v.total_restarts),2)
        self.assertTrue((v.ema_count[2:] > 1).all())
        self.assertEqual(v._restart_dead_codes(torch.randn(8,3)),0)

    def test_intensity_not_normalized_away(self):
        n = SubbandNorm()
        x = torch.randn(1,8,4,4,4)
        torch.testing.assert_close(n(x),x)
        self.assertFalse(torch.allclose(n(x),n(2*x+3)))
        ResBlock3D(8, activation='gelu')(x)

    def test_full_model_backward_both_paths(self):
        for dwt in (True,False):
            for use_vq in (True,False):
                m = VQAutoEncoder(widths=(4,8,8), vq_dim=8, num_codes=16,
                                  decoder_inplanes=16, decoder_res_blk_num=1,
                                  use_dwt=dwt,use_vq=use_vq)
                x = torch.rand(1,1,16,16,16)
                o = m(x)
                loss = (o['recon']-x).abs().mean()+o.get('vq_loss',0)
                loss.backward()
                self.assertEqual(o['recon'].shape,x.shape)
                self.assertTrue(torch.isfinite(m.encoder.intensity_proj.weight.grad).all())
                self.assertGreater(float(m.encoder.intensity_proj.weight.grad.norm()),0)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_cuda_amp_fp32_and_ssim(self):
        x=.5+.001*torch.randn(1,1,12,12,12,device='cuda')
        y=x+.001*torch.randn_like(x)
        s=SSIM3D().cuda()
        expected=s(x,y)
        v=VectorQuantizer(8,3,chunk_size=7).cuda()
        with torch.autocast('cuda',dtype=torch.float16):
            value=s(x,y)
            o=v(torch.randn(1,3,4,4,4,device='cuda',dtype=torch.float16))
        self.assertEqual(value.dtype,torch.float32)
        torch.testing.assert_close(value,expected)
        self.assertLessEqual(float(value),1.000001)
        self.assertEqual(o.loss.dtype,torch.float32)
        self.assertEqual(o.quantized.dtype,torch.float16)
        self.assertEqual(v.ema_weight.dtype,torch.float32)

    def test_mid_epoch_resume_and_validation(self):
        from .train import main
        from .dataset import _NPY_CACHE
        with tempfile.TemporaryDirectory(prefix='vqae_test_') as folder:
            root = Path(folder)
            for case, seed in [('train_case',1),('val_case',2)]:
                p = root / case
                p.mkdir()
                (p / 'gt_volume.nii.gz').touch()
                np.save(p/'gt_volume.npy',np.random.RandomState(seed).rand(20,20,20).astype('float16')*.09)
            split = root/'split.json'
            split.write_text(json.dumps({'train':['train_case'],'val':['val_case']}))
            base = ['--device','cpu','--no-amp','--no-tensorboard',
                    '--datadir',str(root),'--split-json',str(split),'--output-dir',str(root/'runs'),
                    '--patch','16','--samples-per-volume','2','--val-samples-per-volume','1',
                    '--batch-size','1','--widths','4','8','8','--vq-dim','8','--codebook-size','16',
                    '--decoder-inplanes','16','--decoder-res-blocks','1','--epochs','2',
                    '--lr-scheduler','plateau','--save-interval','1','--val-ablation']
            try:
                main(base+['--run-name','cut','--max-steps','1'])
                main(base+['--run-name','continued','--max-steps','3',
                           '--resume',str(root/'runs/cut/ckpt_last.pt')])
                main(base+['--run-name','full','--max-steps','3'])
                a=torch.load(root/'runs/continued/ckpt_last.pt',weights_only=False)
                b=torch.load(root/'runs/full/ckpt_last.pt',weights_only=False)
                self.assertEqual(a['step'],3)
                self.assertEqual((a['epoch'],a['batch_in_epoch']),(1,1))
                self.assertEqual(a['scheduler'],b['scheduler'])
                for k,t in a['model'].items():
                    torch.testing.assert_close(t,b['model'][k],rtol=0,atol=0)
                self.assertTrue((root/'runs/full/ckpt_best.pt').exists())
                self.assertTrue((root/'runs/full/validation/last.png').exists())
            finally:
                for k in list(_NPY_CACHE):
                    if str(root) in k:
                        _NPY_CACHE.pop(k)._mmap.close()

    def test_atomic_checkpoint_keeps_previous_on_failure(self):
        from .checkpoint import atomic_torch_save
        with tempfile.TemporaryDirectory(prefix='vqae_atomic_') as folder:
            path=Path(folder)/'last.pt'
            atomic_torch_save({'step':1},path)
            with patch('torch.save',side_effect=RuntimeError('simulated disk write failure')):
                with self.assertRaises(RuntimeError):
                    atomic_torch_save({'step':2},path)
            self.assertEqual(torch.load(path,weights_only=False)['step'],1)
            self.assertFalse(list(Path(folder).glob('*.tmp')))

    def test_encoder_decoder_interface_batch_and_noncubic(self):
        m=VQAutoEncoder(widths=(4,8,8),vq_dim=12,num_codes=32,
                        decoder_inplanes=32,decoder_res_blk_num=2)
        x=torch.rand(2,1,16,20,24)
        out=m(x)
        self.assertEqual(out['z'].shape,(2,12,4,5,6))
        self.assertEqual(out['quantized'].shape,out['z'].shape)
        self.assertEqual(out['recon'].shape,x.shape)
        self.assertEqual(m.pre_decoder[0].in_channels,12)
        with self.assertRaises(ValueError):
            VQAutoEncoder(decoder_scale=2)


if __name__=='__main__':
    unittest.main()
