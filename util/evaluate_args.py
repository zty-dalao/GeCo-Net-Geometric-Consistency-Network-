import os
import argparse
from pyhocon import ConfigFactory
import datetime
from submodel.vqae_fusion.args import add_vq_arguments, configure_vq
def parse_args():

    parser = argparse.ArgumentParser()
    add_vq_arguments(parser)
    parser.add_argument('--checkpoint', default=None, help='explicit main-model checkpoint; otherwise use resume_name/latest')
    parser.add_argument('--wavelet_transform_module_name', default='sample', choices=['sample', 'QWT'],
                        help='projection preprocessing used during training')
    parser.add_argument('--no-amp', action='store_true', help='disable CUDA inference autocast')
    parser.add_argument("--batch_size", "-B", type=int, default=1, help="Object batch size | right now we only support 1 batch")
    parser.add_argument("--start", type=int, default=0, help="start scanning angle")  # it is recommended to use integer angle
    parser.add_argument("--end", type=int, default=360, help="end scanning angle")
    parser.add_argument("--nviews", "-V", type=int, default=20, help="Number of selected views",)
    parser.add_argument("--angle_sampling", type=str, default="uniform", help="angle sampling strategy | uniform | random")
    parser.add_argument("--expnorm", action="store_false", help="Whether to use exponential projection normalization")
    parser.add_argument("--name", "-n", type=str, default='SVCT_eval', help="experiment name")
    parser.add_argument("--logs_path", type=str, default="evaluate/logs", help="logs output directory",)
    parser.add_argument("--checkpoints_path",type=str,default="train/checkpoints",help="checkpoints resume directory",)
    parser.add_argument("--train_scale", type=int, default=4, help="set downsampling scale manually during training stage")
    parser.add_argument("--decoder_arch", choices=["standard", "spade"], default="standard", help="decoder architecture")
    parser.add_argument("--spade_pattern", choices=["odd", "even", "all", "none"], default="odd", help="Residual Block sites using SPADE")
    parser.add_argument("--spade_last", action="store_true", help="also apply SPADE to res_blk_last BN")
    parser.add_argument("--spade_hidden", type=int, default=16, help="shared SPADE condition hidden channels")
    parser.add_argument("--spade_group_size", type=int, default=4, help="channels sharing one SPADE gamma/beta")
    parser.add_argument("--eval_scale", type=int, default=-1, help="set downsampling scale manually during evaluation stage")
    parser.add_argument("--fusion", type=str, default='ada', help="multi-view feature fusing strategy")
    parser.add_argument("--visual_path", type=str, default="evaluate/visuals", help="visualization output directory", )
    parser.add_argument("--conf", "-c", type=str, default='conf/evaluate.conf', help='Config file')
    parser.add_argument("--datadir", "-D", type=str, default='dataset/dental/syn_data', help="Dataset directory")
    parser.add_argument("--device", type=str, default='cuda:0', help='compute device')
    parser.add_argument("--resume_name", type=str, default=None, help='resume which trained net for evaluate')
    parser.add_argument("--dataname", type=str, default='test', help="evaluate dataname") 
    parser.add_argument("--datatype", type=str, default="dental", help="data type dental | spine | Walnuts")
    parser.add_argument("--encoder_qvariant", type=int, choices=[1, 2, 3, 4, 5], default=1,
                        help="QEncoder variant used by the checkpoint")
    parser.add_argument("--encoder_qblocktype", type=int, choices=[1, 2, 3], default=3,
                        help="QConv replacement inside selected BasicBlocks")
    parser.add_argument("--no-wavelet-input-norm", action="store_true",
                        help="disable the common wavelet input normalization")
    parser.add_argument("--encoder_arch", choices=["standard", "qtail"], default="standard",
                        help="standard or tail-only full quaternion Encoder")
    parser.add_argument("--encoder_qtail_layers", nargs="+", type=str, default=None,
                        help="stage list for qtail Encoder, e.g. 1 2 3")

    args = parser.parse_args()

    conf = ConfigFactory.parse_file(args.conf)
    if args.train_scale!=0:
        conf.put("model.SRGAN.generator.scale", args.train_scale)
    conf.put("model.SRGAN.generator.arch", args.decoder_arch)
    conf.put("model.SRGAN.generator.spade_pattern", args.spade_pattern)
    conf.put("model.SRGAN.generator.spade_last", args.spade_last)
    conf.put("model.SRGAN.generator.spade_hidden", args.spade_hidden)
    conf.put("model.SRGAN.generator.spade_group_size", args.spade_group_size)
    configure_vq(args, conf, parser)
    if args.eval_scale==-1:
        args.eval_scale = args.train_scale  # if not set, use the same scale as training
    if args.vq_fusion and args.eval_scale != conf.get_int('model.SRGAN.generator.scale'):
        parser.error('VQ evaluation currently requires eval_scale == decoder/train_scale')
    conf.put("model.fusion", args.fusion)
    conf.put("model.encoder.q_variant", args.encoder_qvariant)
    conf.put("model.encoder.q_blocktype", args.encoder_qblocktype)
    conf.put("model.encoder.wavelet_input_norm", not args.no_wavelet_input_norm)
    conf.put("model.encoder.arch", args.encoder_arch)
    if args.encoder_qtail_layers is not None:
        conf.put("model.encoder.qtail_layers", args.encoder_qtail_layers)
    
    now = datetime.datetime.now()
    exp_state_list = [now.strftime('%Y-%m-%d %H:%M:%S'), '\n'
                     'Exp name: ' , args.name , '\n' ,
                     'resume name: ', str(args.resume_name), '\n',
                     'dataname: ', args.dataname, '\n', 
                     'config file: ' , args.conf , '\n' ,
                     'Dataset: ' , args.datadir , '\n' ,
                     'datatype: ', args.datatype, '\n' ,
                     'start scanning angle: ', str(args.start), '\n',
                     'end scanning angle: ', str(args.end), '\n',
                     'input views: ' , str(args.nviews) , '\n',
                     'angle sampling: ', args.angle_sampling, '\n',
                     'expnorm: ', "yes" if args.expnorm else "no", '\n',
                     'scale: ' , str(conf['model.SRGAN.generator.scale']) , '\n',
                     'inplanes: ' , str(conf['model.SRGAN.generator.inplanes']) , '\n' ,
                     'fusion strategy: ' , conf['model.fusion'] , '\n',]

    exp_state = ''.join(exp_state_list)
    print(exp_state)
    logs_path = os.path.join(args.logs_path, args.name)
    os.makedirs(logs_path, exist_ok=True)
    f_exp = open(logs_path + '/exp_state.txt', mode='a')
    f_exp.write(exp_state)
    f_exp.close()

    return args,conf
