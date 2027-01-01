"""Shared training, evaluation and smoke-test settings."""
import argparse


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError('expected a positive integer')
    return n


def add_interaction_args(parser):
    group = parser.add_argument_group('interaction decoder')
    group.add_argument('--ray_side', type=positive, default=64, help='ray grid side (>=2)')
    group.add_argument('--interaction_blocks', type=positive, default=2, help='number of updates')
    group.add_argument('--spatial_hidden_channels', type=positive, default=128, help='3D bottleneck width')
    group.add_argument('--message_channels', type=positive, default=256, help='direction message width')
    group.add_argument('--ray_channels', type=positive, default=256, help='ray plane width')
    group.add_argument('--direction_mode', choices=('none', 'graph', 'attention'), default='graph')
    group.add_argument('--block_bn', action=argparse.BooleanOptionalAction, default=True,
                       help='BatchNorm3d after each interaction and first recovery block')


def add_schedule_args(parser):
    residual = parser.add_argument_group('standard decoder ResBlocks')
    residual.add_argument('--res_blk_num', type=positive, help='override ResBlock count from config')
    residual.add_argument('--res_hidden_channels', type=positive,
                          help='channels between the two 3D convolutions (default: inplanes)')
    group = parser.add_argument_group('standard decoder interaction slots')
    group.add_argument('--interaction_insert', nargs='+', type=positive, default=[],
                       help='insert before the listed original ResBlocks (1-based)')
    group.add_argument('--interaction_replace', nargs='+', type=positive, default=[],
                       help='replace the listed original ResBlocks (1-based)')
    group.add_argument('--interaction_share', action=argparse.BooleanOptionalAction, default=True)
    group.add_argument('--interaction_init_scale', type=float, default=0.001)
    group.add_argument('--interaction_norm', choices=('none', 'batch', 'group'), default='none')


def configure_schedule(args, generator, parser):
    from submodel.interaction_block.schedule import positions
    for name in ('res_blk_num', 'res_hidden_channels'):
        value = getattr(args, name, None)
        if value is not None:
            if generator.arch != 'standard':
                parser.error(f'--{name} requires --decoder_arch standard')
            generator.put(name, value)
    if generator.arch == 'standard' and 'res_hidden_channels' not in generator:
        generator.put('res_hidden_channels', generator.inplanes)
    for name in ('interaction_insert', 'interaction_replace', 'interaction_share',
                 'interaction_init_scale', 'interaction_norm'):
        generator.put(name, getattr(args, name))
    try:
        positions(generator)
    except ValueError as exc:
        parser.error(str(exc))


def configure_interaction(args, generator):
    for name in ('ray_side', 'interaction_blocks', 'spatial_hidden_channels',
                 'message_channels', 'ray_channels', 'direction_mode', 'block_bn'):
        generator.put(name, getattr(args, name))
