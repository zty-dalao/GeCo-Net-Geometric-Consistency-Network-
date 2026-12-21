"""Synthetic main-model smoke test with a fusion update and gradient recheck."""

import argparse
import os

import numpy as np
import torch
from pyhocon import ConfigFactory

from models.model import model
from models.render import angle2vec
from .fusion import GlobalGeometryFusion


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--views', type=int, choices=(5, 10, 20), required=True)
    parser.add_argument('--wavelet', choices=('none', 'sample'), default='none')
    parser.add_argument('--encoder_arch', choices=('standard', 'detail_downsample'),
                        default='standard')
    args = parser.parse_args()
    torch.set_num_threads(2)
    os.environ.setdefault('POINT_CHUNK_SIZE', '137')
    for mode in GlobalGeometryFusion.modes:
        run(mode, args)


def run(mode, args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    conf = ConfigFactory.parse_file('conf/train.conf')['model']
    conf.put('fusion', mode)
    conf.put('wavelet_transform_module_name', args.wavelet)
    conf.put('encoder.dim_in', 1 if args.wavelet == 'none' else 4)
    conf.put('encoder.arch', args.encoder_arch)
    torch.manual_seed(7)
    net = model(conf, device=device).train()
    images = torch.rand(args.views, 1, 64, 64, device=device)
    poses = torch.tensor(np.stack([
        angle2vec(a, 0, [0, 0, 0], 700., 500., .438594, .438594)
        for a in np.linspace(0, 2 * np.pi, args.views, endpoint=False)
    ]), dtype=torch.float32, device=device)
    axis = torch.linspace(-2, 2, 8, device=device)
    xyz = torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'), dim=-1)
    prepared = net.preprocess_projections(images)
    scaler = torch.amp.GradScaler(device, init_scale=1024, enabled=device == "cuda")
    assert net.aggregator is None
    optimizer = torch.optim.Adam(net.global_geometry.parameters(), lr=0.001)
    for step in range(2):
        net.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=scaler.is_enabled()):
            net.encoder(prepared, poses)
            output = net(xyz)
            loss = (output - 0.05).abs().mean()
        assert output.shape == (32, 32, 32) and torch.isfinite(output).all()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        for name, param in net.global_geometry.named_parameters():
            assert param.grad is not None and torch.isfinite(param.grad).all(), name
            if step and name.endswith("weight"):
                assert param.grad.abs().max() > 0, name
        if not step:
            scaler.step(optimizer)
            scaler.update()
    print(f'PASS {mode} {device} views={args.views} wavelet={args.wavelet} '
          f'output={tuple(output.shape)}')


if __name__ == '__main__':
    main()

