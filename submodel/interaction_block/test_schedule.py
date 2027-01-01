"""Five-view main model checks for original SRGAN slot scheduling."""
import os
import unittest
from unittest.mock import patch

import numpy as np
import torch
from pyhocon import ConfigFactory

from models.model import model
from models.render import angle2vec
from .schedule import positions


def config(insert=(), replace=(), share=True):
    c = ConfigFactory.parse_file('conf/train.conf')['model']
    c.put('fusion', 'ada')
    c.put('wavelet_transform_module_name', 'none')
    c.put('encoder.arch', 'standard')
    c.put('encoder.dim_in', 1)
    g = c['SRGAN.generator']
    g.put('arch', 'standard')
    g.put('res_blk_num', 6)
    g.put('interaction_insert', list(insert))
    g.put('interaction_replace', list(replace))
    g.put('interaction_share', share)
    return c


class ScheduleTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(7)
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.images = torch.rand(5, 1, 64, 64, device=self.device)
        self.poses = torch.tensor(np.stack([
            angle2vec(a, 0, [0, 0, 0], 700., 500., .438594, .438594)
            for a in np.linspace(0, 2*np.pi, 5, endpoint=False)
        ]), dtype=torch.float32, device=self.device)
        axis = torch.linspace(-4, 4, 8, device=self.device)
        self.xyz = torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'), -1)

    def predict(self, net):
        net.encoder(net.preprocess_projections(self.images), self.poses)
        with patch.dict(os.environ, POINT_CHUNK_SIZE='137'):
            return net(self.xyz)

    def test_invalid(self):
        for ins, rep in [([1], [1]), ([2,2], []), ([], [7]), ([0], [])]:
            with self.assertRaises(ValueError):
                positions(config(ins, rep)['SRGAN.generator'])

    def test_narrow_resblocks_gg_film(self):
        c = config()
        c.put('fusion', 'gg_film')
        c.put('dropout', 0.1)
        c.put('dropout_where', 'all')
        c.put('SRGAN.generator.res_hidden_channels', 192)
        net = model(c, device=self.device).train()
        self.assertEqual(len(net.decoder.res_blk_list), 6)
        for block in net.decoder.res_blk_list:
            self.assertEqual(block[0].weight.shape, (192, 256, 3, 3, 3))
            self.assertEqual(block[3].weight.shape, (256, 192, 3, 3, 3))
        out = self.predict(net)
        self.assertEqual(out.shape, (32, 32, 32))
        self.assertTrue(torch.isfinite(out).all())
        out.square().mean().backward()
        for block in net.decoder.res_blk_list:
            for conv in (block[0], block[3]):
                grad = conv.weight.grad
                self.assertTrue(torch.isfinite(grad).all() and grad.abs().max() > 0)

    @torch.no_grad()
    def test_zero_insert_matches_baseline(self):
        baseline = model(config(), device=self.device).eval()
        net = model(config([1, 2, 6]), device=self.device).eval()
        diff = net.load_state_dict(baseline.state_dict(), strict=False)
        self.assertFalse(diff.unexpected_keys)
        self.assertTrue(all(k.startswith('decoder.schedule.') for k in diff.missing_keys))
        for scale in net.decoder.schedule.scales.values():
            scale.zero_()
        torch.testing.assert_close(self.predict(net), self.predict(baseline), atol=0, rtol=0)

    def test_slots(self):
        for ins, rep, share in [([3,5], [], True), ([], [1,5], False), ([1,2], [5], True)]:
            with self.subTest(insert=ins, replace=rep, shared=share):
                net = model(config(ins, rep, share), device=self.device).train()
                schedule = net.decoder.schedule
                self.assertEqual(len(schedule.cores), 1 if share else len(ins+rep))
                self.assertEqual(len(schedule.scales), len(ins+rep))
                trace = []
                schedule.register_forward_hook(lambda m, a, out: trace.append(('I', a[0])))
                expected = []
                for i, block in enumerate(net.decoder.res_blk_list, 1):
                    if i in ins+rep:
                        expected.append(('I', i))
                    if i in rep:
                        self.assertIsNone(block)
                    else:
                        expected.append(('R', i))
                        block.register_forward_hook(lambda m, a, out, i=i: trace.append(('R', i)))
                with torch.autocast(device_type=self.device, enabled=self.device == 'cuda'):
                    out = self.predict(net)
                self.assertEqual(trace, expected)
                self.assertEqual(out.shape, (32, 32, 32))
                self.assertTrue(torch.isfinite(out).all())
                optimizer = torch.optim.Adam(net.parameters(), lr=1e-4)
                scaler = torch.amp.GradScaler(self.device, enabled=self.device == "cuda")
                scaler.scale((out - 0.05).abs().mean()).backward()
                scaler.unscale_(optimizer)
                for p in [*schedule.scales.values(), *(c.write.weight for c in schedule.cores.values()),
                          net.aggregator.input_fc[0].weight]:
                    self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().max() > 0)
                scale = next(iter(schedule.scales.values()))
                before = scale.detach().clone()
                scaler.step(optimizer)
                scaler.update()
                self.assertFalse(torch.equal(scale, before))
                print(self.device, trace)


if __name__ == '__main__':
    unittest.main()
