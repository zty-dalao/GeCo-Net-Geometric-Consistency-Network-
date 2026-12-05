"""Real dental forward/backward smoke; reduced spatial size is explicit.

python -m submodel.vqae_fusion.smoke --vq_checkpoint runs/server_ready_b2/ckpt_best.pt
"""
import argparse
import copy
import gc
import json
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.data import default_collate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--vq_checkpoint', required=True)
    parser.add_argument('--datadir', default='./dataset/dental/syn_data')
    parser.add_argument('--volume_size', type=int, default=64)
    parser.add_argument('--projection_size', type=int, default=128)
    parser.add_argument('--nviews', type=int, default=5)
    parser.add_argument('--steps', type=int, default=1)
    parser.add_argument('--no_teacher', action='store_true')
    parser.add_argument('--init_checkpoint', default=None)
    parser.add_argument('--device', default='cuda')
    opts = parser.parse_args()
    torch.manual_seed(123)
    if opts.volume_size < 16 or opts.volume_size % 4 or opts.projection_size < 16 or opts.steps < 1:
        parser.error('volume_size >=16 divisible by 4, projection_size>=16 and steps>=1 required')
    from util.train_args import parse_args
    from data.Dataset import CBCTDataset
    from models.model import model
    from trainer import trainer
    run = f'vq_smoke_v{opts.nviews}_teacher{int(not opts.no_teacher)}_{time.time_ns()}'
    root = Path('tmp') / 'vq_fusion_smoke'
    main_argv = ['train.py', '--is_train', '--name', run, '--device', opts.device,
                 '--datadir', opts.datadir, '--nviews', str(opts.nviews), '--epochs', '1',
                 '--vq_fusion', '--vq_checkpoint', opts.vq_checkpoint,
                 '--logs_path', str(root / 'logs'), '--checkpoints_path', str(root / 'checkpoints'),
                 '--visual_path', str(root / 'visuals'), '--init_lr', '0.00001',
                 '--dropout', '0.1', '--dropout_where', 'all']
    if not opts.no_teacher:
        main_argv.append('--vq_gt_align')
    if opts.init_checkpoint:
        main_argv.extend(['--init_checkpoint', opts.init_checkpoint])
    original = sys.argv
    try:
        sys.argv = main_argv
        args, conf = parse_args()
    finally:
        sys.argv = original
    # Bound expensive ray/metric checks for a smoke, retaining all loss paths.
    conf.put('render.ray_batch_size', 32)
    conf.put('render.chunksize', 256)
    dataset_args = copy.copy(args)
    dataset_args.device = 'cpu'
    dataset = CBCTDataset(dataset_args, stage='train')
    sample = dataset[0]
    original_h, original_w = sample['images'].shape[-2:]
    n = opts.projection_size
    sample['images'] = F.interpolate(sample['images'], size=(n, n), mode='area')
    # Keep the same detector physical extent after resizing pixels.
    sample['poses'][:, 6:9] *= original_w / n
    sample['poses'][:, 9:12] *= original_h / n
    size = opts.volume_size
    sample['3Dvolume'] = F.interpolate(sample['3Dvolume'][None, None], size=(size,) * 3,
                                      mode='trilinear', align_corners=True)[0, 0]
    sample['paras']['volume_resolution'] = [size] * 3
    sample['paras']['volume_spacing'] = [float(x) / size for x in sample['paras']['volume_phy']]
    data = default_collate([sample])
    dataset.dataset_split = dataset.dataset_split[:1]
    net = model(conf['model'], device=args.device)
    job = trainer(net, [data], [data], [data], [data], args, conf, device=args.device)
    frozen_before = {k: v.detach().cpu().clone() for k, v in net.vq_fusion.state_dict().items()
                     if k.startswith(('quantizer.', 'teacher_encoder.'))}
    query_before = net.vq_fusion.query.weight.detach().clone()
    restore_before = net.vq_fusion.restore.weight.detach().clone()
    if str(args.device).startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start = time.perf_counter()
    net.train()
    for step in range(opts.steps):
        losses = job.train_step(data, compute_ssim=False)
        print(f'SMOKE_STEP {step + 1}: {json.dumps(losses)}', flush=True)
        if not all(torch.isfinite(torch.tensor(value)) for value in losses.values()):
            raise AssertionError('Non-finite loss/metric')
    for key, before in frozen_before.items():
        torch.testing.assert_close(net.vq_fusion.state_dict()[key].cpu(), before, rtol=0, atol=0)
    if torch.equal(net.vq_fusion.restore.weight, restore_before):
        raise AssertionError('Return projection did not learn')
    if not opts.no_teacher and torch.equal(net.vq_fusion.query.weight, query_before):
        raise AssertionError('Query projection did not learn from GT alignment')
    # No teacher may run on validation/test, even if it is present in the state.
    hook = None
    if net.vq_fusion.teacher_encoder is not None:
        def forbidden(*unused):
            raise AssertionError('GT teacher leaked into inference')
        hook = net.vq_fusion.teacher_encoder.register_forward_pre_hook(forbidden)
    net.eval()
    with torch.no_grad():
        metrics = job.test_step(data)
        # Also exercise the standalone evaluate.py preprocessing/inference path.
        import evaluate as evaluation
        from unittest.mock import patch
        from types import SimpleNamespace
        evaluation.args = SimpleNamespace(expnorm=args.expnorm, eval_scale=4,
                                          wavelet_transform_module_name='sample')
        evaluation.data = data
        evaluation.device = args.device
        evaluation.G_render = net
        evaluation.amp_enabled = job.amp_enabled
        evaluation.divide = job.divide
        evaluation.clamp_min = job.clamp_min
        evaluation.clamp_max = job.clamp_max
        evaluation.visual_path = str(root / 'visuals')
        evaluation.obj_index = sample['obj_index']
        with patch.object(evaluation, 'tensor2nii'):
            standalone = evaluation.test_step()
        if standalone['psnr_3d_clamp'] != metrics['psnr_3d_clamp']:
            raise AssertionError('Standalone evaluation differs from trainer inference')
    if hook is not None:
        hook.remove()
    job.save_ckpt(0)
    saved = torch.load(job.latest_model_path, map_location='cpu', weights_only=False)
    if 'G_optim' not in saved or not any(k.startswith('vq_fusion.') for k in saved['G_render']):
        raise AssertionError('Incomplete main-model checkpoint')
    from submodel.vqae_fusion import FrozenVQResidualFusion
    portable = FrozenVQResidualFusion(dict(checkpoint=job.latest_model_path,
                                          gt_align=not opts.no_teacher), channels=net.decoder.inplanes)
    portable.load_state_dict({k[len('vq_fusion.'):]: v for k, v in saved['G_render'].items()
                             if k.startswith('vq_fusion.')}, strict=True)
    torch.testing.assert_close(portable.quantizer.codebook, net.vq_fusion.quantizer.codebook.cpu())
    del portable
    # Exercise the actual trainer strict resume path including Adam/scheduler/scaler.
    job.load_ckpt()
    if job.begin_epochs != 1:
        raise AssertionError('Resume epoch cursor not restored')
    if str(args.device).startswith('cuda'):
        torch.cuda.synchronize()
    result = dict(status='PASS', nviews=opts.nviews, teacher=not opts.no_teacher,
                  volume_size=size, projection_size=n, steps=opts.steps,
                  standalone_evaluate_pass=True,
                  elapsed_sec=time.perf_counter() - start, test=metrics,
                  checkpoint=job.latest_model_path)
    if str(args.device).startswith('cuda'):
        result['peak_allocated_GiB'] = torch.cuda.max_memory_allocated() / 1024**3
        result['peak_reserved_GiB'] = torch.cuda.max_memory_reserved() / 1024**3
    out = root / (run + '.json')
    out.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('SMOKE_RESULT ' + json.dumps(result), flush=True)
    if job.writer is not None:
        job.writer.close()
    del saved, job, net
    gc.collect()


if __name__ == '__main__':
    main()
