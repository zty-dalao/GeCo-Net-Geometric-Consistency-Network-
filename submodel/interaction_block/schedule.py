"""One-based slots in the original SRGAN residual stack."""
import math
import torch
from torch import nn

from .block import branch_norm, update_center
from .core import InteractionCore


def positions(conf):
    insert = list(conf.get('interaction_insert', []))
    replace = list(conf.get('interaction_replace', []))
    slots = insert + replace
    if not slots:
        return set(), set()
    if conf.get('arch', 'standard') != 'standard' or conf.inplanes != 256:
        raise ValueError('interaction positions require --decoder_arch standard and 256 channels')
    if len(slots) != len(set(slots)):
        raise ValueError('duplicate or overlapping interaction positions')
    if any(not 1 <= i <= conf.res_blk_num for i in slots):
        raise ValueError(f'interaction positions must be in 1..{conf.res_blk_num}')
    return set(insert), set(replace)


class InteractionSchedule(nn.Module):
    def __init__(self, conf, slots):
        super().__init__()
        self.shared = conf.get('interaction_share', True)
        init = float(conf.get('interaction_init_scale', 0.001))
        if not math.isfinite(init):
            raise ValueError('interaction_init_scale must be finite')
        keys = [str(i) for i in sorted(slots)]
        self.cores = nn.ModuleDict({
            key: InteractionCore(message_channels=conf.get('message_channels', 256),
                                 ray_channels=conf.get('ray_channels', 256),
                                 ray_side=conf.get('ray_side', 64),
                                 direction_mode=conf.get('direction_mode', 'graph'))
            for key in (['shared'] if self.shared else keys)
        })
        self.norms = nn.ModuleDict({k: branch_norm(conf.get('interaction_norm', 'none'))
                                    for k in keys})
        self.scales = nn.ParameterDict({
            k: nn.Parameter(torch.full((1, 256, 1, 1, 1), init)) for k in keys
        })

    def forward(self, slot, center, observations):
        key = str(slot)
        core = self.cores['shared' if self.shared else key]
        return update_center(core, center, observations, self.norms[key], self.scales[key])
