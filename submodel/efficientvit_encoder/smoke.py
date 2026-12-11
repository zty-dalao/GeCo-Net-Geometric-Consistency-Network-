"""Real dental smoke through actual args/model/trainer/evaluate/checkpoint code.

Default: 5 original 512² projections, two 128³ training steps, 256³ inference.
The reduced training volume is intentional for the local 8 GiB GPU; it is NOT a
claim that full 256³ training fits. Nothing in the dataset or train presets is
resized/changed by this runner.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import torch
from torch.nn import functional as F
from torch.utils.data import default_collate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', choices=['raw','resize','native','both','all','qwt_resize','qwt_native'], default='all')
    parser.add_argument('--nviews', type=int, default=5)
    parser.add_argument('--volume_size', type=int, default=128)
    parser.add_argument('--inference_size', type=int, default=256)
    parser.add_argument('--steps', type=int, default=2)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--datadir', default='./dataset/dental/syn_data')
    opts = parser.parse_args()
    if opts.nviews < 2 or opts.steps < 1:
        parser.error('nviews >= 2 and steps >= 1 are required')
    if any(n < 16 or n % 4 for n in [opts.volume_size, opts.inference_size]):
        parser.error('volume_size/inference_size must be >=16 and divisible by 4')
    if opts.variant in ('both','all'):
        # Separate CUDA processes, so memory/optimizer caches do not carry over.
        for variant in (['raw','resize','native'] if opts.variant=='all' else ['resize','native']):
            subprocess.run([sys.executable, '-m', 'submodel.efficientvit_encoder.smoke',
                '--variant', variant, '--nviews', str(opts.nviews), '--volume_size', str(opts.volume_size),
                '--inference_size', str(opts.inference_size), '--steps', str(opts.steps),
                '--device', opts.device, '--datadir', opts.datadir], check=True)
        return

    from util.train_args import parse_args
    from util.evaluate_args import parse_args as parse_eval_args
    from data.Dataset import CBCTDataset
    from models.model import model
    from models.render import predict_3d_volume
    from trainer import trainer

    torch.set_num_threads(4)
    torch.manual_seed(2026)
    os.environ.setdefault('POINT_CHUNK_SIZE', '20000')
    root = Path('tmp/efficientvit_encoder_smoke')
    name = f'b0_{opts.variant}_{time.time_ns()}'
    preset = 'conf/train_efficientvit_b0.conf'
    wavelet = 'none' if opts.variant=='raw' else ('QWT' if opts.variant.startswith('qwt') else 'sample')
    restore = opts.variant in ('resize','qwt_resize')
    projection_args = ['--encoder_arch','efficientvit_b0','--wavelet_transform_module_name',wavelet,
                       '--wavelet_restore_resolution' if restore else '--no-wavelet_restore_resolution']
    argv = ['train.py', '-c', preset, '-n', name, '-D', opts.datadir,
            '--datatype', 'dental', '--nviews', str(opts.nviews), '--device', opts.device,
            '--is_train', '--epochs', '1', '--dropout', '.1', '--dropout_where', 'all',
            '--logs_path', str(root/'logs'), '--checkpoints_path', str(root/'checkpoints'),
            '--visual_path', str(root/'visuals')]
    argv.extend(projection_args)
    with patch.object(sys, 'argv', argv):
        args, conf = parse_args()
    # Real projection loss, with a smaller ray batch only for a quick smoke.
    conf.put('render.ray_batch_size', 32)
    conf.put('render.chunksize', 256)
    dataset_args = copy.copy(args)
    dataset_args.device = 'cpu'
    sample = CBCTDataset(dataset_args, stage='train')[0]
    n = opts.volume_size
    sample['3Dvolume'] = F.interpolate(sample['3Dvolume'][None, None], size=(n,)*3,
                                     mode='trilinear', align_corners=True)[0,0]
    sample['paras']['volume_resolution'] = [n]*3
    sample['paras']['volume_spacing'] = [float(v)/n for v in sample['paras']['volume_phy']]
    data = default_collate([sample])
    net = model(conf['model'], device=opts.device)
    job = trainer(net, [data], [data], [data], [], args, conf, device=opts.device)
    cuda = str(opts.device).startswith('cuda')
    adapter = net.encoder.adapt_stem.weight
    stem = net.encoder.backbone.input_stem.op_list[0].conv.weight
    before = [p.detach().clone() for p in [adapter, stem]]
    fixed_filters = {k:v.clone() for k,v in net.projection_preprocessor.state_dict().items()}
    if cuda:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start = time.perf_counter()
    net.train()
    for step in range(opts.steps):
        losses = job.train_step(data, compute_ssim=step==0)
        assert all(torch.isfinite(torch.tensor(v)) for v in losses.values()), losses
        print('SMOKE_TRAIN', opts.variant, step+1, losses, flush=True)
    for previous, param in zip(before, [adapter, stem]):
        assert not torch.equal(previous, param.detach()), 'Optimizer did not update B0/adapter'
        assert param.grad is not None and torch.isfinite(param.grad).all(), 'Invalid B0/adapter gradient'
    for key, value in net.projection_preprocessor.state_dict().items():
        torch.testing.assert_close(value, fixed_filters[key], atol=0, rtol=0)
    train_peak = torch.cuda.max_memory_allocated()/1024**3 if cuda else None
    shapes = [list(t.shape) for t in net.encoder.latent_list]
    assert [t[1] for t in shapes] == [16,16,32,64,128]
    assert tuple(sample['images'].shape) == (opts.nviews,1,512,512)

    net.eval()
    with torch.no_grad():
        metrics = job.test_step(data)
        assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
    job.save_ckpt(0)
    job.load_ckpt()
    assert job.begin_epochs == 1
    assert job.G_optim.state[adapter]['step'].item() >= 1
    # Exercise the REAL standalone evaluation CLI and preprocessing path.
    eval_argv = ['evaluate.py', '-c', preset, '-n', name, '-D', opts.datadir,
                 '--datatype', 'dental', '--nviews', str(opts.nviews), '--device', opts.device,
                 '--dropout', '.1', '--dropout_where', 'all', '--logs_path', str(root/'eval_logs')]
    eval_argv.extend(projection_args)
    with patch.object(sys, 'argv', eval_argv):
        eval_args, eval_conf = parse_eval_args()
    assert eval_conf['model.encoder.arch'] == conf['model.encoder.arch']
    assert eval_conf['model.encoder.dim_in'] == conf['model.encoder.dim_in']
    import evaluate as ev
    ev.args, ev.data, ev.device, ev.G_render = eval_args, data, opts.device, net
    ev.amp_enabled, ev.divide = job.amp_enabled, job.divide
    ev.clamp_min, ev.clamp_max = job.clamp_min, job.clamp_max
    ev.visual_path, ev.obj_index = str(root/'visuals'), sample['obj_index']
    with torch.no_grad(), patch.object(ev, 'tensor2nii'):
        standalone = ev.test_step()
    assert standalone['psnr_3d_clamp'] == metrics['psnr_3d_clamp']
    assert standalone['ssim_3d_clamp'] == metrics['ssim_3d_clamp']

    # Verify the normal full-size inference shape after training/checkpoint reload.
    net.eval()
    job.G_optim.zero_grad(set_to_none=True)
    with torch.no_grad():
        images = torch.exp(-sample['images'].to(opts.device)/job.divide)
        poses = sample['poses'].to(opts.device)
        bands = job.preprocess_projections(images)
        if cuda:
            torch.cuda.synchronize()
        t = time.perf_counter()
        with job.amp_context():
            net.encoder(bands, poses)
            volume = predict_3d_volume(net, torch.tensor([opts.inference_size]*3, device=opts.device),
                torch.tensor(sample['paras']['volume_origin'], device=opts.device),
                torch.tensor(sample['paras']['volume_phy'], device=opts.device), 4, opts.device)
        if cuda:
            torch.cuda.synchronize()
        full_inference_sec = time.perf_counter()-t
        assert tuple(volume.shape) == (opts.inference_size,)*3
        assert torch.isfinite(volume).all()
    result = dict(status='PASS', variant=opts.variant, wavelet=wavelet, restore_resolution=restore,
        input_channels=net.encoder.dim_in, nviews=opts.nviews, steps=opts.steps,
        training_volume_size=n, inference_volume_shape=list(volume.shape), projection_shape=list(sample['images'].shape),
        encoder_input_hw=list(net.encoder.encoder_hw), feature_shapes=shapes,
        metadata=net.native_encoder_config, amp=job.amp_enabled, train_peak_allocated_GiB=train_peak,
        elapsed_sec=time.perf_counter()-start, full_inference_sec=full_inference_sec,
        metrics=metrics, standalone_metrics=standalone, checkpoint=job.latest_model_path,
        optimizer_updated=True, gradients_finite=True, fixed_filters_unchanged=True)
    root.mkdir(parents=True, exist_ok=True)
    (root/f'{opts.variant}_latest.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('SMOKE_RESULT', json.dumps(result), flush=True)
    if job.writer is not None:
        job.writer.close()


if __name__ == '__main__':
    main()
