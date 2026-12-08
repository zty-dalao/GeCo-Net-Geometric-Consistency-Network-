"""Real dental smoke with ORIGINAL 512² projections; compact 3D volume optional."""
import argparse
import copy
import json
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.data import default_collate


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--nviews', type=int, default=5)
    p.add_argument('--volume_size', type=int, default=128)
    p.add_argument('--steps', type=int, default=2)
    p.add_argument('--device', default='cuda')
    p.add_argument('--vq_checkpoint', default=None, help='also check frozen codebook + GT alignment')
    opts = p.parse_args()
    if opts.volume_size < 16 or opts.volume_size % 4 or opts.steps < 1:
        p.error('volume_size>=16 divisible by 4; steps>=1')
    from util.train_args import parse_args
    from data.Dataset import CBCTDataset
    from models.model import model
    from trainer import trainer
    torch.manual_seed(123)
    root = Path('tmp/native_wavelet_smoke')
    name = f'native_v{opts.nviews}_{time.time_ns()}'
    argv = ['train.py', '-c', 'conf/train_wavelet_native.conf', '-n', name,
            '--nviews', str(opts.nviews), '--device', opts.device, '--is_train',
            '--dropout', '0.1', '--dropout_where', 'all', '--epochs', '1',
            '--logs_path', str(root / 'logs'), '--checkpoints_path', str(root / 'checkpoints'),
            '--visual_path', str(root / 'visuals')]
    if opts.vq_checkpoint:
        argv.extend(['--vq_fusion', '--vq_gt_align', '--vq_checkpoint', opts.vq_checkpoint])
    original = sys.argv
    try:
        sys.argv = argv
        args, conf = parse_args()
    finally:
        sys.argv = original
    conf.put('render.ray_batch_size', 32)
    conf.put('render.chunksize', 256)
    dataset_args = copy.copy(args)
    dataset_args.device = 'cpu'
    sample = CBCTDataset(dataset_args, stage='train')[0]
    n = opts.volume_size
    sample['3Dvolume'] = F.interpolate(sample['3Dvolume'][None, None], size=(n,) * 3,
                                      mode='trilinear', align_corners=True)[0, 0]
    sample['paras']['volume_resolution'] = [n] * 3
    sample['paras']['volume_spacing'] = [float(v) / n for v in sample['paras']['volume_phy']]
    data = default_collate([sample])
    net = model(conf['model'], device=opts.device)
    job = trainer(net, [data], [data], [data], [], args, conf, device=opts.device)
    frozen = ({k: v.detach().cpu().clone() for k, v in net.vq_fusion.state_dict().items()
               if k.startswith(('quantizer.', 'teacher_encoder.'))} if opts.vq_checkpoint else {})
    net.train()
    if opts.device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start = time.perf_counter()
    for step in range(opts.steps):
        losses = job.train_step(data, compute_ssim=step == 0)
        if not all(torch.isfinite(torch.tensor(v)) for v in losses.values()):
            raise AssertionError('Non-finite loss/metric')
        print('SMOKE_STEP', step + 1, losses, flush=True)
    shapes = [list(x.shape) for x in net.encoder.latent_list]
    assert [x[-2:] for x in shapes] == [[259, 259], [259, 259], [259, 259], [130, 130], [65, 65]]
    net.eval()
    with torch.no_grad():
        metrics = job.test_step(data)
        # Exercise standalone evaluate preprocessing and its strict checkpoint input.
        import evaluate as ev
        from types import SimpleNamespace
        from unittest.mock import patch
        ev.args = SimpleNamespace(expnorm=args.expnorm, eval_scale=4,
                                  wavelet_transform_module_name='sample', diffvox_steps=0)
        ev.data, ev.device, ev.G_render = data, opts.device, net
        ev.amp_enabled, ev.divide = job.amp_enabled, job.divide
        ev.clamp_min, ev.clamp_max = job.clamp_min, job.clamp_max
        ev.visual_path, ev.obj_index = str(root / 'visuals'), sample['obj_index']
        with patch.object(ev, 'tensor2nii'):
            standalone = ev.test_step()
        assert standalone['psnr_3d_clamp'] == metrics['psnr_3d_clamp']
    for key, value in frozen.items():
        torch.testing.assert_close(net.vq_fusion.state_dict()[key].cpu(), value, rtol=0, atol=0)
    job.save_ckpt(0)
    job.load_ckpt()
    assert job.begin_epochs == 1
    result = dict(status='PASS', nviews=opts.nviews, volume_size=n, projection_hw=list(sample['images'].shape[-2:]),
                  feature_shapes=shapes, origin_yx=net.encoder.origin_yx,
                  elapsed_sec=time.perf_counter() - start, vq_teacher=bool(opts.vq_checkpoint), metrics=metrics)
    if opts.device.startswith('cuda'):
        result['peak_allocated_GiB'] = torch.cuda.max_memory_allocated() / 1024**3
    root.mkdir(parents=True, exist_ok=True)
    (root / (name + '.json')).write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('SMOKE_RESULT', json.dumps(result), flush=True)
    if job.writer is not None:
        job.writer.close()


if __name__ == '__main__':
    main()
