"""Shared train/evaluate CLI options for the frozen codebook branch."""


def add_vq_arguments(parser):
    group = parser.add_argument_group('frozen VQ-AE residual fusion')
    group.add_argument('--vq_fusion', action='store_true', help='enable frozen codebook residual branch')
    group.add_argument('--vq_checkpoint', default=None, help='full VQ-AE checkpoint (.pt/.pth, arbitrary filename)')
    group.add_argument('--vq_codebook_path', default=None, help='optional separate codebook .pt/.pth/.npy; overrides vq_checkpoint codebook')
    group.add_argument('--vq_encoder_checkpoint', default=None, help='optional separate teacher encoder checkpoint')
    group.add_argument('--vq_gt_align', action='store_true', help='enable frozen GT encoder alignment during training only')
    group.add_argument('--vq_align_weight', type=float, default=0.1, help='weight of GT latent L1 alignment loss')
    group.add_argument('--vq_residual_scale', type=float, default=0.1, help='residual coefficient H + scale * restore(code)')
    group.add_argument('--vq_after_block', type=int, default=2, help='insert after this existing decoder residual block, numbered from 1')
    group.add_argument('--vq_chunk_size', type=int, default=4096, help='maximum queries per nearest-code distance block')


def configure_vq(args, conf, parser):
    if args.vq_gt_align and not args.vq_fusion:
        parser.error('--vq_gt_align requires --vq_fusion')
    if args.vq_fusion and not (args.vq_checkpoint or args.vq_codebook_path):
        parser.error('--vq_fusion requires --vq_checkpoint or --vq_codebook_path')
    if args.vq_fusion and args.vq_gt_align and not (args.vq_encoder_checkpoint or args.vq_checkpoint):
        parser.error('--vq_gt_align requires encoder weights via --vq_checkpoint/--vq_encoder_checkpoint')
    if args.vq_fusion and conf.get_int('model.SRGAN.generator.scale') != 4:
        parser.error('VQ-AE fusion currently requires --train_scale=4 (GT encoder stride is 4)')
    if not 1 <= args.vq_after_block <= conf.get_int('model.SRGAN.generator.res_blk_num'):
        parser.error('--vq_after_block is outside the decoder residual block range')
    for key in ('checkpoint', 'codebook_path', 'encoder_checkpoint', 'gt_align',
                'align_weight', 'residual_scale', 'after_block', 'chunk_size'):
        conf.put('model.vq_fusion.' + key, getattr(args, 'vq_' + key))
    conf.put('model.vq_fusion.enabled', args.vq_fusion)
    conf.put('model.vq_fusion.clamp_max', conf.get_float(f'data.{args.datatype}.clamp_max'))
