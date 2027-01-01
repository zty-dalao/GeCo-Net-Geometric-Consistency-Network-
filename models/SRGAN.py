# 3D pytorch implementation of SRGAN, only generator part
import torch.nn as nn
from submodel.interaction_block.schedule import InteractionSchedule, positions
import math
import torch.nn.functional as F

class up_blk(nn.Module):
    def __init__(self, in_ch, out_ch, act, up,):
        super(up_blk, self).__init__()
        self.up = up
        self.conv1 = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, ),
            act,
        )
        self.conv2 = nn.Sequential(
            nn.Conv3d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, ),
            act,
        )

    def forward(self, x):
        x = self.conv1(x)
        x = F.interpolate(x, scale_factor=self.up, mode='trilinear', align_corners=True, )
        x = self.conv2(x)
        return x

class generator(nn.Module):
    def __init__(self, conf=None):
        super(generator, self).__init__()
        self.scale = conf.scale
        self.inplanes = conf.inplanes
        self.res_blk_num = conf.res_blk_num
        self.res_hidden_channels = conf.get('res_hidden_channels', self.inplanes)
        if not isinstance(self.res_hidden_channels, int) or self.res_hidden_channels < 1:
            raise ValueError('res_hidden_channels must be a positive integer')
        self.up_blk_num = int(math.log2(self.scale))
        self.activation = conf.activation
        self.normalization = conf.normalization
        if self.activation == 'ReLU':
            self.act = nn.ReLU(inplace=True)
        elif self.activation == 'GELU':
            self.act = nn.GELU()
        if self.normalization == 'Batch':
            self.norm = nn.BatchNorm3d
        elif self.normalization == 'Instance':
            self.norm = nn.InstanceNorm3d
        self.channel_reduce_factor = conf.channel_reduce_factor
        # 主模型 dropout：由 models/model.py 通过 --dropout/--dropout_where 写入，
        # 0.0 表示关闭（相应位置退化成 nn.Identity，不引入参数）。
        self.dropout_p = float(conf.get('dropout', 0.0) or 0.0)

        # input block
        self.in_blk = nn.Sequential(
            nn.Conv3d(self.inplanes, self.inplanes, kernel_size=3, stride=1, padding=1, ),
            self.norm(self.inplanes),
            self.act,
        )
        # # residual block
        insert, replace = positions(conf)
        self.interaction_slots = insert | replace
        # Preserve checkpoint indices of all surviving convolutions.
        self.res_blk_list = nn.ModuleList(
            None if i in replace else self.make_res_blk() for i in range(1, self.res_blk_num + 1))
        self.res_blk_last = nn.Sequential(
            nn.Conv3d(self.inplanes, self.inplanes, kernel_size=3, stride=1, padding=1, ),
            self.norm(self.inplanes),
        )
        # upsampling block
        self.up_blk_list = nn.ModuleList()
        for i in range(self.up_blk_num):
            if i<2:
                channel_in = self.inplanes//(self.channel_reduce_factor**i)
                channel_out = self.inplanes//(self.channel_reduce_factor**(i+1))
            else:
                channel_in =  self.inplanes//(self.channel_reduce_factor**2)
                channel_out = self.inplanes // (self.channel_reduce_factor**2)
            self.up_blk_list.append(up_blk(channel_in,channel_out,self.act,2))
        # output block
        self.out_blk = nn.Sequential(
            nn.Conv3d(channel_out, 1, kernel_size=3, stride=1, padding=1, ),
        )

        self.schedule = InteractionSchedule(conf, self.interaction_slots) if self.interaction_slots else None

    def make_res_blk(self):
        hidden = self.res_hidden_channels
        res_blk = nn.Sequential(
            nn.Conv3d(self.inplanes, hidden, kernel_size=3, padding=1),
            self.norm(hidden),
            self.act,
            nn.Conv3d(hidden, self.inplanes, kernel_size=3, padding=1),
            self.norm(self.inplanes),
            # 放在残差块第二次 norm 之后（等价于 drop 在加回 shortcut 之前）；
            # dropout_p=0 时是 nn.Identity，输出与改动前完全一致。
            nn.Dropout3d(self.dropout_p) if self.dropout_p > 0 else nn.Identity(),
        )
        return res_blk

    def forward(self,x, feature_modifier=None, after_block=2, observations=None):
        # input stage
        x = self.in_blk(x)

        # residual stage
        final_residual = x
        for i, blk in enumerate(self.res_blk_list):
            if i + 1 in self.interaction_slots:
                if not observations:
                    raise ValueError('scheduled interaction requires per-view observations')
                x = self.schedule(i + 1, x, observations)
            if blk is not None:
                x = self.act(blk(x) + x)
            # 可选冻结码本残差修正；放在已有块之后，不增加/重排原有块。
            if feature_modifier is not None and i + 1 == after_block:
                x = feature_modifier(x)
        x = self.res_blk_last(x)
        x = x + final_residual
        x = self.act(x)

        # upsampling stage
        for i, blk in enumerate(self.up_blk_list):
            x = self.up_blk_list[i](x)

        # output stage
        x = self.out_blk(x)
        return x
