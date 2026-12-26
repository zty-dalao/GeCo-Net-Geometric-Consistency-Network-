import os
import argparse
from submodel.interaction_decoder.args import add_interaction_args, configure_interaction, add_schedule_args, configure_schedule
from pyhocon import ConfigFactory
import datetime
from submodel.vqae_fusion.args import add_vq_arguments, configure_vq
from submodel.native_wavelet_encoder.config import configure_native_encoder
from submodel.efficientvit_encoder.config import configure_efficientvit_encoder
from submodel.wavelet_preprocess.args import add_projection_arguments, configure_projection
def parse_args():

    parser = argparse.ArgumentParser()
    add_vq_arguments(parser)
    add_projection_arguments(parser)
    parser.add_argument('--init_checkpoint', default=None,
                        help='warm start matching main layers; reset optimizer/scheduler/epoch; do not combine with --resume')
    parser.add_argument('--init_lr', type=float, default=None, help='override initial learning rate (e.g. 1e-5 for fine tuning)')
    parser.add_argument("--batch_size", "-B", type=int, default=1, help="Object batch size | right now we only support 1 batch")
    parser.add_argument("--start", type=int, default=0, help="start scanning angle")  # it is recommended to use integer angle
    parser.add_argument("--end", type=int, default=360, help="end scanning angle")
    parser.add_argument("--nviews", "-V", type=int, default=20, help="Number of selected views",)
    parser.add_argument("--angle_sampling", type=str, default="uniform", help="angle sampling strategy | uniform | random")
    parser.add_argument("--expnorm", action="store_false", help="Whether to use exponential projection normalization") 
    parser.add_argument("--train_scale", type=int, default=4, help="set downsampling scale manually during training stage")
    add_interaction_args(parser)
    add_schedule_args(parser)
    parser.add_argument("--decoder_arch", choices=["standard", "spade", "interaction"], default="standard", help="decoder architecture")
    parser.add_argument("--spade_pattern", choices=["odd", "even", "all", "none"], default="odd", help="Residual Block sites using SPADE")
    parser.add_argument("--spade_last", action="store_true", help="also apply SPADE to res_blk_last BN")
    parser.add_argument("--spade_hidden", type=int, default=16, help="shared SPADE condition hidden channels")
    parser.add_argument("--spade_group_size", type=int, default=4, help="channels sharing one SPADE gamma/beta")
    # 原始代码：
    # parser.add_argument("--fusion", type=str, default='ada', help="multi-view feature fusing strategy")

    '''
    这是为 QuaternionGlobalSetMixer 新增的参数解析代码。
    fusion 控制 aggregator 的使用方式：ada、qglobal 或 parallel。
    '''
    parser.add_argument(
        "--fusion",
        type=str,
        default='ada',
        choices=[
            'local', 'meanmlp', 'varmlp',
            'ada', 'max', 'mean',
            'qglobal', 'parallel', 'qweight',
            'ray_shared', 'ray_fdk', 'ray_depth', 'ring_gnn',
            'gg_channel', 'gg_film', 'gg_dynamic', 'identity'
        ],
        help="multi-view feature fusing strategy",
    )
    parser.add_argument(
        "--qglobal_geometry_channels",
        type=int,
        default=4,
        help="number of geometry channels for QuaternionGlobalSetMixer",
    )
    parser.add_argument('--ring_hidden_channels', type=int, default=64,
                        help='hidden width of the ring GNN fusion')
    parser.add_argument('--ring_layers', type=int, default=2,
                        help='number of geometry-conditioned ring message-passing layers')
    parser.add_argument(
        "--qglobal_mix_channels",
        action="store_true",
        help="enable optional cross-quaternion-channel mixing",
    )
    parser.add_argument(
        "--qglobal_lambda",
        type=float,
        default=1.0,
        help="residual weight of the quaternion branch in parallel mode",
    )
    parser.add_argument(
        "--ray_bins",
        type=int,
        default=4096,
        help="quantization bins used to group points belonging to one detector ray",
    )
    parser.add_argument(
        "--ray_hidden_channels",
        type=int,
        default=32,
        help="width of the per-ray weight head",
    )
    parser.add_argument(
        "--ray_depth_lambda",
        type=float,
        default=0.1,
        help="maximum depth correction amplitude in ray_depth mode",
    )
    parser.add_argument(
        "--ray_fdk_sod",
        type=float,
        default=1.0,
        help="scale hook for the normalized FDK-style geometry factor",
    )
    parser.add_argument("--name", "-n", type=str, default='SVCT_train', help="experiment name")
    parser.add_argument("--logs_path", type=str, default="train/logs", help="logs output directory",)
    parser.add_argument("--checkpoints_path",type=str,default="train/checkpoints",help="checkpoints output directory",)
    parser.add_argument("--visual_path",type=str,default="train/visuals",help="visualization output directory",)
    parser.add_argument("--epochs",type=int,default=500,help="number of epochs to train",)
    parser.add_argument('--train_ssim_interval', type=int, default=None,
                        help='compute training SSIM every N epochs, including epoch 0; default from conf (10)')
    parser.add_argument("--datadir", "-D", type=str, default='dataset/dental/syn_data', help="Dataset directory")
    parser.add_argument("--conf", "-c", type=str, default='conf/train.conf', help='Config file')
    parser.add_argument("--device", type=str, default='cuda', help='compute device')
    parser.add_argument("--no-amp", action="store_true", help="disable CUDA automatic mixed precision")
    parser.add_argument("--is_train", action="store_true", help="Training or visualization")
    parser.add_argument("--resume", "-r", action="store_true", help="continue training")
    parser.add_argument("--resume_name", type=str, default=None, help='resume which trained net for continue training')
    parser.add_argument("--datatype", type=str, default="dental", help="data type dental | spine | Walnuts")
    parser.add_argument("--gd1_lambda", type=float, default=1.0, help='weight for gradient loss')
    parser.add_argument("--mse_lambda_2d", type=float, default=0.01, help='weight for projection loss') 

    # Optional inference-time DiffVox refinement for periodic dental val/test.
    parser.add_argument("--diffvox_steps", type=int, default=0, choices=range(0, 6),
                        help="voxel-refinement updates during periodic dental val/test; 0 disables")
    parser.add_argument("--diffvox_interval", type=int, default=10,
                        help="run DiffVox every N epochs even if test runs more frequently")
    parser.add_argument("--diffvox_root", type=str, default="../DiffVox")
    parser.add_argument("--diffvox_lr", type=float, default=1e-4)
    parser.add_argument("--diffvox_rays_per_step", type=int, default=16384)
    parser.add_argument("--diffvox_n_points", type=int, default=300)
    parser.add_argument("--diffvox_tv_coeff", type=float, default=0.1)
    parser.add_argument("--diffvox_init_coeff", type=float, default=0.1)
    parser.add_argument("--diffvox_seed", type=int, default=2026)
    parser.add_argument("--diffvox_save_steps", action="store_true",
                        help="save every periodic val/test refinement step as attenuation NIfTI")

    # ---- 正则化：dropout + 显式 L2 ----
    # 两个开关默认都关闭（0.0 / none），因此不改变原论文实验的默认行为。
    parser.add_argument(
        "--dropout", type=float, default=0.0,
        help="main-model dropout probability, 0 disables it; must be in [0, 1)",
    )
    parser.add_argument(
        "--dropout_where", type=str, default="latent",
        help="comma-separated dropout positions: encoder,latent,volume,decoder | "
             "all | none. Only used when --dropout > 0. Default 'latent'.",
    )
    parser.add_argument(
        "--l2_lambda", type=float, default=0.0,
        help="weight of the explicit L2 penalty 0.5*sum(w^2) added to G_loss, 0 disables it",
    )
    parser.add_argument(
        "--l2_include_1d", action="store_true",
        help="also penalize 1-D parameters (biases, norm weights) in the L2 term",
    )


    # 小波变换模块 
    parser.add_argument("--wavelet_transform_module_name", choices=['none','sample','QWT'], default=None,
                        help='none: grayscale; sample: real DWT; QWT: quaternion wavelet; default from config')

    parser.add_argument(
        "--encoder_qvariant", type=int, choices=[1, 2, 3, 4, 5], default=1,
        help="QEncoder variant: 1=original real baseline; 2=conv1; "
             "3=conv1+layer1; 4=+layer2; 5=all stages",
    )
    parser.add_argument(
        "--encoder_qblocktype", type=int, choices=[1, 2, 3], default=3,
        help="QConv replacement inside selected BasicBlocks: 1=first conv, "
             "2=second conv, 3=both",
    )
    parser.add_argument(
        "--no-wavelet-input-norm", action="store_true",
        help="disable the common component-wise normalization of [LL,LH,HL,HH]",
    )
    parser.add_argument(
        "--encoder_arch", choices=["standard", "qtail", "native_wavelet", "detail_downsample",
                                   "efficientvit_b0", "efficientvit_b0_resize", "efficientvit_b0_native"], default=None,
        help="Encoder architecture; use efficientvit_b0 with independent wavelet/resize options",
    )
    parser.add_argument(
        "--encoder_qtail_layers", nargs="+", type=str, default=None,
        help="stage list for qtail Encoder, e.g. --encoder_qtail_layers 1 2 3",
    )

    args = parser.parse_args()
    if args.diffvox_steps and args.datatype != 'dental':
        parser.error('--diffvox_steps currently supports only --datatype=dental')
    if args.diffvox_interval < 1:
        parser.error('--diffvox_interval must be positive')
    if args.resume and args.init_checkpoint:
        parser.error('--init_checkpoint and --resume are mutually exclusive')
    if args.init_lr is not None and (not 0 < args.init_lr < float('inf')):
        parser.error('--init_lr must be positive and finite')
    if args.train_ssim_interval is not None and args.train_ssim_interval < 1:
        parser.error('--train_ssim_interval must be >=1')

    conf = ConfigFactory.parse_file(args.conf)
    configure_projection(args, conf, parser)
    if args.train_scale!=0:
        conf.put("model.SRGAN.generator.scale", args.train_scale)   # 如果命令行指定了 --train_scale（且不为0），则覆盖配置文件里生成器（Generator）的上采样倍数
    conf.put("model.SRGAN.generator.arch", args.decoder_arch)
    configure_interaction(args, conf['model.SRGAN.generator'])
    configure_schedule(args, conf['model.SRGAN.generator'], parser)
    conf.put("model.SRGAN.generator.spade_pattern", args.spade_pattern)
    conf.put("model.SRGAN.generator.spade_last", args.spade_last)
    conf.put("model.SRGAN.generator.spade_hidden", args.spade_hidden)
    conf.put("model.SRGAN.generator.spade_group_size", args.spade_group_size)
    configure_vq(args, conf, parser)
    if args.init_lr is not None:
        conf.put('lr_sche.init_lr', args.init_lr)
    if args.train_ssim_interval is not None:
        conf.put('train.print.train_ssim_interval', args.train_ssim_interval)
    conf.put("model.fusion", args.fusion)

    # 原始代码：这里只把 fusion 写入配置，没有 qglobal 参数。

    '''
    这是为 QuaternionGlobalSetMixer 新增的配置传递代码。
    命令行参数会写入 model.qglobal，models/model.py 会读取这些值。
    '''
    conf.put("model.qglobal.geometry_channels", args.qglobal_geometry_channels)
    conf.put("model.qglobal.mix_channels", args.qglobal_mix_channels)
    conf.put("model.qglobal.lambda", args.qglobal_lambda)
    conf.put("model.ray_fusion.ray_bins", args.ray_bins)
    conf.put("model.ray_fusion.hidden_channels", args.ray_hidden_channels)
    conf.put("model.ray_fusion.depth_lambda", args.ray_depth_lambda)
    conf.put("model.ray_fusion.fdk_sod", args.ray_fdk_sod)
    if args.ring_hidden_channels < 1 or args.ring_layers < 1:
        parser.error('--ring_hidden_channels and --ring_layers must be positive')
    conf.put('model.ring_gnn.hidden_channels', args.ring_hidden_channels)
    conf.put('model.ring_gnn.layers', args.ring_layers)

    conf.put("train.G_loss.gd1_lambda", args.gd1_lambda)
    conf.put("train.G_loss.mse_lambda_2d", args.mse_lambda_2d)

    # 正则化参数写入配置：model.dropout 由 models/model.py 读取，
    # train.G_loss.l2_* 由 trainer.py 读取。
    conf.put("model.dropout", args.dropout)
    conf.put("model.dropout_where", args.dropout_where)
    conf.put("train.G_loss.l2_lambda", args.l2_lambda)
    conf.put("train.G_loss.l2_include_1d", args.l2_include_1d)

    # 这一行是为了在训练阶段将命令行参数传递给配置文件中的小波变换模块名称，以便在模型构建时使用正确的小波变换模块。
    conf.put("model.wavelet_transform_module_name", args.wavelet_transform_module_name)
    conf.put("model.encoder.q_variant", args.encoder_qvariant)
    conf.put("model.encoder.q_blocktype", args.encoder_qblocktype)
    conf.put("model.encoder.wavelet_input_norm", not args.no_wavelet_input_norm)
    configure_native_encoder(args, conf, parser)
    configure_efficientvit_encoder(args, conf, parser)
    if args.encoder_qtail_layers is not None:
        conf.put("model.encoder.qtail_layers", args.encoder_qtail_layers)
    
    now = datetime.datetime.now()
    exp_state_list = [now.strftime('%Y-%m-%d %H:%M:%S'), '\n'
                     'Exp name: ' , args.name , '\n' ,
                     'Training or not: ' , "yes" if args.is_train else "no" , '\n' ,
                     'Resume: ' , "yes" if args.resume else "no" , '\n' ,
                     'resume name: ', str(args.resume_name), '\n',
                     'config file: ' , args.conf , '\n' ,
                     'Dataset: ' , args.datadir , '\n' ,
                     'datatype: ', args.datatype, '\n' ,
                     'start scanning angle: ', str(args.start), '\n',
                     'end scanning angle: ', str(args.end), '\n',
                     'input views: ' , str(args.nviews) , '\n',
                     'angle sampling: ', args.angle_sampling, '\n',
                     'expnorm: ', "yes" if args.expnorm else "no", '\n',
                     'ray_batch_size: ', str(conf['render.ray_batch_size']), '\n',
                     'factor: ', str(conf['render.factor']), '\n' ,
                     'scale: ' , str(conf['model.SRGAN.generator.scale']) , '\n',
                     'fusion: ', str(conf['model.fusion']), '\n',
                     'decoder: ', str(dict(conf['model.SRGAN.generator'])), '\n',
                     'inplanes: ' , str(conf['model.SRGAN.generator.inplanes']) , '\n' ,
                     'mse_lambda_2d: ', str(conf['train.G_loss.mse_lambda_2d']), '\n',
                     'mse_lambda_3d: ', str(conf['train.G_loss.mse_lambda_3d']), '\n',
                     'gd1_lambda: ', str(conf['train.G_loss.gd1_lambda']), '\n',
                     'encoder_qvariant: ', str(conf['model.encoder.q_variant']), '\n',
                     'encoder_qblocktype: ', str(conf['model.encoder.q_blocktype']), '\n',
                     'wavelet_input_norm: ', str(conf['model.encoder.wavelet_input_norm']), '\n',
                     'encoder_arch: ', str(conf['model.encoder.arch']), '\n',
                     'encoder_qtail_layers: ', str(conf['model.encoder.qtail_layers']), '\n',

                    #  这一行是为了在实验状态中记录小波变换模块的名称，以便在训练日志中清楚地看到使用了哪种小波变换模块。
                     'wavelet_transform_module_name: ', str(conf['model.wavelet_transform_module_name']), '\n',
                     'dropout: ', str(conf['model.dropout']), '\n',
                     'dropout_where: ', str(conf['model.dropout_where']), '\n',
                     'l2_lambda: ', str(conf['train.G_loss.l2_lambda']), '\n',
                      'l2_include_1d: ', str(conf['train.G_loss.l2_include_1d']), '\n',
                      'diffvox steps: ', str(args.diffvox_steps), '\n',
                      'diffvox interval: ', str(args.diffvox_interval), '\n',
                      'diffvox lr: ', str(args.diffvox_lr), '\n',
                      'diffvox rays per step: ', str(args.diffvox_rays_per_step), '\n',
                      'diffvox n points: ', str(args.diffvox_n_points), '\n']

    exp_state = ''.join(exp_state_list) # 拼接并打印到终端（''.join(exp_state_list)）
    exp_state += ('vq_fusion: ' + str(dict(conf['model.vq_fusion'])) + '\n'
                  'native_wavelet: ' + str(dict(conf.get('model.native_wavelet', {}))) + '\n'
                  'projection: ' + str(dict(conf.get('model.projection', {}))) + '\n'
                  'init_checkpoint: ' + str(args.init_checkpoint) + '\n'
                  'train_ssim_interval: ' + str(conf['train.print.train_ssim_interval']) + '\n'
                  'init_lr: ' + str(conf['lr_sche.init_lr']) + '\n')
    print(exp_state)
    logs_path = os.path.join(args.logs_path, args.name)
    os.makedirs(logs_path, exist_ok=True)   # 创建日志文件夹
    f_exp = open(logs_path + '/exp_state.txt', mode='a')    # 最终文件会存放在 ./logs/你的实验名称/exp_state.txt。并且以追加的方式
    f_exp.write(exp_state)
    f_exp.close()

    return args,conf    # conf 对象此时存储的已经是被 args 覆盖之后的最终生效参数
