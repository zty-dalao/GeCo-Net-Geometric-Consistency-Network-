"""One small real main-model training step for 5, 10 and 20 views."""

import argparse

import numpy as np
import torch
from pyhocon import ConfigFactory

from models.model import model
from models.render import angle2vec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--views', type=int, choices=(5, 10, 20), required=True)
    parser.add_argument('--wavelet', choices=('none', 'sample'), default='none')
    parser.add_argument('--encoder_arch', choices=('standard', 'detail_downsample'),
                        default='standard')
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    conf = ConfigFactory.parse_file('conf/train.conf')['model']
    conf.put('fusion', 'ring_gnn')
    conf.put('wavelet_transform_module_name', args.wavelet)
    conf.put('encoder.dim_in', 1 if args.wavelet == 'none' else 4)
    conf.put('encoder.arch', args.encoder_arch)
    net = model(conf, device=device).train()
    images = torch.rand(args.views, 1, 64, 64, device=device)
    poses = torch.tensor(np.stack([
        angle2vec(a, 0, [0, 0, 0], 700., 500., .438594, .438594)
        for a in np.linspace(0, 2 * np.pi, args.views, endpoint=False)
    ]), dtype=torch.float32, device=device)
    axis = torch.linspace(-2, 2, 8, device=device)
    xyz = torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'), dim=-1)
    prepared = net.preprocess_projections(images)
    with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == 'cuda'):
        net.encoder(prepared, poses)
        output = net(xyz)
        loss = output.square().mean()
    loss.backward()
    grad = net.ring_gnn.correction.weight.grad
    if output.shape != (32, 32, 32) or grad is None or not torch.isfinite(grad).all():
        raise RuntimeError('Ring GNN main-model forward/backward failed')
    peak = torch.cuda.max_memory_allocated() / 2**20 if device == 'cuda' else 0
    print(f'PASS views={args.views} wavelet={args.wavelet} arch={args.encoder_arch} '
          f'output={tuple(output.shape)} '
          f'peak_allocated_MiB={peak:.1f}')


if __name__ == '__main__':
    main()
