import unittest

import torch
from torch import nn

from . import InteractionBlock


def inputs(size, device):
    n = size**3
    v = torch.randn(1, 256, size, size, size, device=device, requires_grad=True)
    y = torch.randn(5, n, 256, device=device, requires_grad=True)
    e = torch.rand(5, n, 8, device=device) * 2 - 1
    theta = torch.arange(5, device=device) * (2 * torch.pi / 5)
    e[:, :, 2] = theta.sin()[:, None]
    e[:, :, 3] = theta.cos()[:, None]
    e[:, :, 5:] = nn.functional.normalize(e[:, :, 5:], dim=-1)
    e[:, 0, 0] = 2
    return v, y, e


class BlockTest(unittest.TestCase):
    def test_modes_and_masks(self):
        torch.manual_seed(7)
        v, y, e = inputs(3, 'cpu')
        for mode, norm in [('graph', 'none'), ('attention', 'batch'), ('none', 'group')]:
            block = InteractionBlock(message_channels=16, ray_channels=8, ray_side=4,
                                     direction_mode=mode, norm=norm, init_scale=1)
            self.assertFalse(any(isinstance(m, nn.Conv3d) for m in block.modules()))
            out = block(v, y, e)
            torch.testing.assert_close(out[..., 0, 0, 0], v[..., 0, 0, 0])
            out.square().mean().backward()
            for name, param in block.named_parameters():
                self.assertTrue(param.grad is not None and torch.isfinite(param.grad).all(), name)
            block.eval()
            with torch.no_grad():
                expected = block(v, y, e)
                block.chunk_size = 7
                order = [3, 0, 4, 2, 1]
                torch.testing.assert_close(block(v, y[order], e[order]), expected)
                block.scale.zero_()
                torch.testing.assert_close(block(v, y, e), v, atol=0, rtol=0)

    def test_five_views(self):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        v, y, e = inputs(8, device)
        block = InteractionBlock(chunk_size=137).to(device)
        with torch.autocast(device_type=device, enabled=device == 'cuda'):
            out = block(v, y, e)
        self.assertEqual(v.shape, out.shape)
        out.square().sum().backward()
        for t in (v, y, block.predict.weight, block.write.weight, block.read.weight,
                  block.scale, block.neighbor.weight):
            self.assertTrue(torch.isfinite(t.grad).all() and t.grad.abs().max() > 0)
        print('5 views', device, tuple(out.shape))


if __name__ == '__main__':
    unittest.main()
