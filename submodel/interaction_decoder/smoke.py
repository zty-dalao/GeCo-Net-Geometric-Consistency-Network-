"""Synthetic five-view end-to-end test. Run from the repository root."""
import argparse
import os
import numpy as np
import torch
from pyhocon import ConfigFactory
from models.model import model
from models.render import angle2vec
from submodel.global_geometry import GlobalGeometryFusion
from .args import add_interaction_args, configure_interaction


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--size', type=int, default=8)
    parser.add_argument('--fusion', choices=(*GlobalGeometryFusion.modes, 'identity'), default='gg_film')
    add_interaction_args(parser)
    parser.add_argument('--inference', action='store_true')
    args = parser.parse_args()
    torch.manual_seed(7)
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    config = ConfigFactory.parse_file('conf/train.conf')['model']
    config.put('fusion', args.fusion)
    config.put('SRGAN.generator.arch', 'interaction')
    configure_interaction(args, config['SRGAN.generator'])
    config.put('wavelet_transform_module_name', 'none')
    config.put('encoder.arch', 'standard')
    config.put('encoder.dim_in', 1)
    net = model(config, device=device).train(not args.inference)
    assert net.aggregator is None
    assert (net.global_geometry is None) == (args.fusion == 'identity')
    assert net.global_geometry is None or net.global_geometry.score is None
    assert len(net.decoder.spatial) == args.interaction_blocks
    norms = [m for m in net.decoder.modules() if isinstance(m, torch.nn.BatchNorm3d)]
    assert len(norms) == (args.interaction_blocks + 1 if args.block_bn else 0)
    images = torch.rand(5, 1, 64, 64, device=device)
    poses = torch.tensor(np.stack([
        angle2vec(a, 0, [0, 0, 0], 700., 500., .438594, .438594)
        for a in np.linspace(0, 2*np.pi, 5, endpoint=False)
    ]), dtype=torch.float32, device=device)
    axis = torch.linspace(-4, 4, args.size, device=device)
    xyz = torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'), -1)
    os.environ.setdefault('POINT_CHUNK_SIZE', '137' if args.size <= 8 else '8192')
    scaler = torch.amp.GradScaler(device, init_scale=512, enabled=device == 'cuda')
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-4)
    with torch.set_grad_enabled(not args.inference), torch.autocast(
            device_type=device, dtype=torch.float16, enabled=scaler.is_enabled()):
        net.encoder(net.preprocess_projections(images), poses)
        out = net(xyz)
        assert out.shape == (4*args.size,)*3 and torch.isfinite(out).all()
        loss = (out - 0.05).abs().mean()
    if not args.inference:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        for name, param in net.decoder.named_parameters():
            assert param.grad is not None and torch.isfinite(param.grad).all(), name
        assert all(m.num_batches_tracked.item() == 1 for m in norms)
        layers = [net.decoder.write, net.decoder.read, *(b[0] for b in net.decoder.spatial)]
        if args.interaction_blocks > 1:
            layers.append(net.decoder.predict)
        if args.direction_mode != 'none':
            layers.append(net.decoder.neighbor)
        if args.direction_mode == 'attention':
            layers.append(net.decoder.direction_qk)
        if net.global_geometry is not None:
            layers.append(net.global_geometry.gate)
        for layer in layers:
            assert layer.weight.grad.abs().max() > 0, layer
        assert any(p.grad is not None and p.grad.abs().max() > 0 for p in net.encoder.parameters())
        before = net.decoder.write.weight.detach().clone()
        scaler.step(optimizer)
        scaler.update()
        assert not torch.equal(before, net.decoder.write.weight)
    if args.size <= 8:
        net.eval()
        with torch.no_grad():
            net.encoder(net.preprocess_projections(images), poses)
            ref = net(xyz)
            os.environ['POINT_CHUNK_SIZE'] = str(args.size**3)
            torch.testing.assert_close(net(xyz), ref, atol=2e-5, rtol=1e-4)
            order = [4, 1, 3, 0, 2]
            net.encoder(net.preprocess_projections(images[order]), poses[order])
            torch.testing.assert_close(net(xyz), ref, atol=2e-5, rtol=1e-4)
    peak = torch.cuda.max_memory_allocated()/2**20 if device == 'cuda' else 0
    print(f'PASS {args.fusion} {args.direction_mode} blocks={args.interaction_blocks} '
          f'bn={args.block_bn} device={device} train={not args.inference} '
          f'views=5 output={tuple(out.shape)} peak_MiB={peak:.1f} '
          f'decoder_params={sum(p.numel() for p in net.decoder.parameters())}')


if __name__ == '__main__':
    main()

