"""One small end-to-end forward/backward step through the main model."""

import argparse

import numpy as np
import torch
from pyhocon import ConfigFactory

from models.model import model
from models.render import angle2vec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--wavelet', choices=('none', 'sample'), default='none')
    args = parser.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    conf = ConfigFactory.parse_file('conf/train.conf')['model']
    conf.put('encoder.arch', 'detail_downsample')
    conf.put('encoder.dim_in', 1 if args.wavelet == 'none' else 4)
    conf.put('wavelet_transform_module_name', args.wavelet)
    conf.put('projection.restore_resolution', True)
    net = model(conf, device=device).train()
    images = torch.rand(5, 1, 64, 64, device=device)
    poses = torch.tensor(np.stack([
        angle2vec(a, 0, [0, 0, 0], 700., 500., .438594, .438594)
        for a in np.linspace(0, 2 * np.pi, 5, endpoint=False)
    ]), dtype=torch.float32, device=device)
    axis = torch.linspace(-2, 2, 16, device=device)
    xyz = torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'), dim=-1)
    prepared = net.preprocess_projections(images)
    with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == 'cuda'):
        net.encoder(prepared, poses)
        output = net(xyz)
        loss = output.square().mean()
    loss.backward()
    grad = net.encoder.model.conv1.weight.grad
    if output.shape != (64, 64, 64) or grad is None or not torch.isfinite(grad).all():
        raise RuntimeError('Main model forward/backward check failed')
    peak = torch.cuda.max_memory_allocated() / 2**20 if device == 'cuda' else 0
    print(f'PASS wavelet={args.wavelet} output={tuple(output.shape)} '
          f'loss={loss.item():.6g} peak_allocated_MiB={peak:.1f}')


if __name__ == '__main__':
    main()
