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


def configure_interaction(args, generator):
    for name in ('ray_side', 'interaction_blocks', 'spatial_hidden_channels',
                 'message_channels', 'ray_channels', 'direction_mode', 'block_bn'):
        generator.put(name, getattr(args, name))
