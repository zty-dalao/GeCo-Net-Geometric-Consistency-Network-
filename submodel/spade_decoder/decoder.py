"""Memory-aware 3-D SPADE decoder.

SPADE is inserted after the second normalization layer of selected residual
blocks.  The condition trunk is shared, while each selected block owns its
own gamma/beta head.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class _ModulationHead(nn.Module):
    def __init__(self, hidden, channels, group_size=4):
        super().__init__()
        self.channels = channels
        self.group_size = max(1, int(group_size))
        self.groups = math.ceil(channels / self.group_size)
        self.gamma = nn.Conv3d(hidden, self.groups, 3, padding=1)
        self.beta = nn.Conv3d(hidden, self.groups, 3, padding=1)
        # Zero initialization makes a new SPADE branch initially identical to BN.
        nn.init.zeros_(self.gamma.weight)
        nn.init.zeros_(self.gamma.bias)
        nn.init.zeros_(self.beta.weight)
        nn.init.zeros_(self.beta.bias)

    def forward(self, f):
        gamma = self.gamma(f).repeat_interleave(self.group_size, dim=1)
        beta = self.beta(f).repeat_interleave(self.group_size, dim=1)
        return gamma[:, :self.channels], beta[:, :self.channels]


class _SPADE(nn.Module):
    def __init__(self, channels, norm, hidden, group_size=4):
        super().__init__()
        self.norm = norm(channels)
        self.head = _ModulationHead(hidden, channels, group_size)

    def forward(self, x, condition):
        normalized = self.norm(x)
        gamma, beta = self.head(condition)
        return normalized * (1.0 + gamma) + beta


class _ResidualBlock(nn.Module):
    def __init__(self, channels, norm, act, spade, hidden, group_size, dropout=0.0):
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1)
        self.norm1 = norm(channels)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1)
        self.norm2 = _SPADE(channels, norm, hidden, group_size) if spade else norm(channels)
        self.act = act
        self.spade = spade
        # 主模型 dropout：位置与 models/SRGAN.py 的残差块保持一致（第二次 norm 之后）。
        self.dropout = nn.Dropout3d(dropout) if dropout and dropout > 0 else nn.Identity()

    def forward(self, x, condition=None):
        residual = self.conv1(x)
        residual = self.act(self.norm1(residual))
        residual = self.conv2(residual)
        residual = self.norm2(residual, condition) if self.spade else self.norm2(residual)
        residual = self.dropout(residual)
        return self.act(x + residual)


class _UpBlock(nn.Module):
    def __init__(self, in_channels, out_channels, act):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, padding=1)
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, padding=1)
        self.act = act

    def forward(self, x):
        x = self.act(self.conv1(x))
        x = F.interpolate(x, scale_factor=2, mode="trilinear", align_corners=True)
        return self.act(self.conv2(x))


class SPADEGenerator3d(nn.Module):
    """Drop-in replacement for ``models.SRGAN.generator``.

    ``spade_pattern`` selects residual blocks numbered from one:
    ``odd`` = 1,3,5; ``even`` = 2,4,6; ``all`` = 1..6; ``none`` disables it.
    ``spade_last`` optionally modulates ``res_blk_last`` after its BN.
    """
    def __init__(self, conf=None):
        super().__init__()
        get = lambda key, default: conf.get(key, default) if conf is not None else default
        self.scale = int(get("scale", 4))
        self.inplanes = int(get("inplanes", 256))
        self.res_blk_num = int(get("res_blk_num", 6))
        self.channel_reduce_factor = int(get("channel_reduce_factor", 4))
        activation = get("activation", "GELU")
        normalization = get("normalization", "Batch")
        pattern = str(get("spade_pattern", "odd")).lower()
        self.spade_pattern = pattern
        self.spade_last = bool(get("spade_last", False))
        hidden = int(get("spade_hidden", 16))
        group_size = int(get("spade_group_size", 4))
        # 主模型 dropout：由 models/model.py 通过 --dropout/--dropout_where 写入。
        dropout_p = float(get("dropout", 0.0) or 0.0)
        self.spade_hidden = hidden
        self.spade_group_size = group_size
        act = nn.ReLU(inplace=True) if activation == "ReLU" else nn.GELU()
        norm = nn.BatchNorm3d if normalization == "Batch" else nn.InstanceNorm3d

        self.in_conv = nn.Conv3d(self.inplanes, self.inplanes, 3, padding=1)
        self.in_norm = norm(self.inplanes)
        self.act = act

        if pattern == "odd":
            selected = {i for i in range(1, self.res_blk_num + 1) if i % 2 == 1}
        elif pattern == "even":
            selected = {i for i in range(1, self.res_blk_num + 1) if i % 2 == 0}
        elif pattern == "all":
            selected = set(range(1, self.res_blk_num + 1))
        elif pattern in ("none", "off"):
            selected = set()
        else:
            raise ValueError("spade_pattern must be odd, even, all, or none")
        self.selected_blocks = tuple(sorted(selected))

        # One shared condition trunk. The default condition is the decoder input
        # feature volume, so the existing model forward signature remains intact.
        self.condition_trunk = nn.Sequential(
            nn.Conv3d(self.inplanes, hidden, 3, padding=1),
            nn.SiLU(inplace=True),
        )
        self.blocks = nn.ModuleList([
            _ResidualBlock(self.inplanes, norm, act, i in selected, hidden, group_size, dropout_p)
            for i in range(1, self.res_blk_num + 1)
        ])
        self.last_conv = nn.Conv3d(self.inplanes, self.inplanes, 3, padding=1)
        self.last_norm = (_SPADE(self.inplanes, norm, hidden, group_size)
                          if self.spade_last else norm(self.inplanes))

        up_count = int(math.log2(self.scale))
        self.up_blocks = nn.ModuleList()
        channel_out = self.inplanes
        for i in range(up_count):
            channel_in = self.inplanes // (self.channel_reduce_factor ** min(i, 2))
            channel_out = self.inplanes // (self.channel_reduce_factor ** min(i + 1, 2))
            self.up_blocks.append(_UpBlock(channel_in, channel_out, act))
        self.out_conv = nn.Conv3d(channel_out, 1, 3, padding=1)

    def forward(self, x, condition=None, feature_modifier=None, after_block=2):
        # A caller may supply a geometry/confidence volume; otherwise use the
        # input feature volume as a safe, shape-compatible condition.
        if condition is None:
            condition = x
        shared_condition = self.condition_trunk(condition)
        x = self.act(self.in_norm(self.in_conv(x)))
        initial = x
        for index, block in enumerate(self.blocks, start=1):
            x = block(x, shared_condition)
            if feature_modifier is not None and index == after_block:
                x = feature_modifier(x)
        x = self.last_conv(x)
        x = self.last_norm(x, shared_condition) if self.spade_last else self.last_norm(x)
        x = self.act(x + initial)
        for block in self.up_blocks:
            x = block(x)
        return self.out_conv(x)
