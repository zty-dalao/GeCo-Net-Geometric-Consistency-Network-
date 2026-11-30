import os
import torch
import torch.nn as nn
from models.ResEncoder import ResEncoder
from submodel.qencoder_variants import QEncoderVariant
from submodel.qtail_encoder import QTailResEncoder
from models.SRGAN import generator
from models.aggregator import adafusor, localfusor, meanfusor, varfusor
'''导入四元数aggregate'''
from submodel.quaternion_global_relation import QuaternionGlobalSetMixer, QuaternionWeightFusor
from submodel.ray_shared_backprojection import RaySharedFusion
from submodel.spade_decoder import SPADEGenerator3d

# Main Model
class model(nn.Module):
    def __init__(self, model_conf=None, device=None):
        super(model, self).__init__()
        self.device = device
        self.encoder_conf = model_conf['encoder']
        self.decoder_conf = model_conf['SRGAN.generator']
        self.last_layer = model_conf['last_layer']
        self.fusion = model_conf['fusion']
        # ``encoder.arch=qtail`` selects the tail-only full-QBlock Encoder.
        # Otherwise retain the existing q_variant/original selection.
        encoder_arch = self.encoder_conf.get('arch', 'standard')
        if encoder_arch == 'qtail':
            self.encoder = QTailResEncoder(
                self.encoder_conf,
                tail_layers=self.encoder_conf.get('qtail_layers', []),
            ).to(device)
        else:
            # ``q_variant`` selects the existing controlled Encoder. Keeping
            # the fallback makes old checkpoints/configs loadable.
            encoder_q_variant = self.encoder_conf.get('q_variant', None)
            if encoder_q_variant is None:
                self.encoder = ResEncoder(self.encoder_conf).to(device)
            else:
                self.encoder = QEncoderVariant(
                    self.encoder_conf,
                    q_variant=encoder_q_variant,
                    wavelet_input_norm=self.encoder_conf.get('wavelet_input_norm', True),
                    q_blocktype=self.encoder_conf.get('q_blocktype', 3),
                ).to(device)
        decoder_arch = self.decoder_conf.get('arch', 'standard')
        self.decoder = (SPADEGenerator3d(self.decoder_conf)
                        if decoder_arch == 'spade' else generator(self.decoder_conf)).to(device)

        # 原始代码：根据 fusion 选择一个传统实值 aggregator。
        # self.aggregator_conf = model_conf['aggregator']
        # if self.fusion == 'local':
        #     self.aggregator = localfusor(self.aggregator_conf).to(device)
        # if self.fusion == 'meanmlp':
        #     self.aggregator = meanfusor(self.aggregator_conf).to(device)
        # if self.fusion == 'varmlp':
        #     self.aggregator = varfusor(self.aggregator_conf).to(device)
        # if self.fusion == 'ada':
        #     self.aggregator = adafusor(self.aggregator_conf).to(device)

        '''
        这是为 QuaternionGlobalSetMixer 新增的代码。

        fusion 支持以下模式：
            ada     ：只使用原始 adafusor；
            qglobal  ：只使用 O(V) 四元数全局关系聚合器；
            parallel ：原始 adafusor 与四元数聚合器并行，再做残差融合。

        默认参数保持与当前项目兼容；如果配置文件中没有 qglobal 配置，
        则使用 geometry_channels=4、lambda=1.0、mix_channels=False。
        '''
        self.aggregator_conf = model_conf['aggregator']
        self.aggregator = None
        self.qglobal_aggregator = None
        self.qweight_aggregator = None
        self.ray_fusion = None

        if self.fusion == 'local':
            self.aggregator = localfusor(self.aggregator_conf).to(device)
        elif self.fusion == 'meanmlp':
            self.aggregator = meanfusor(self.aggregator_conf).to(device)
        elif self.fusion == 'varmlp':
            self.aggregator = varfusor(self.aggregator_conf).to(device)
        elif self.fusion in ('ada', 'parallel'):
            self.aggregator = adafusor(self.aggregator_conf).to(device)

        qglobal_conf = model_conf.get('qglobal', None)
        if qglobal_conf is None:
            qglobal_geometry_channels = 4
            qglobal_mix_channels = False
            self.qglobal_lambda = 1.0
        else:
            qglobal_geometry_channels = qglobal_conf.get('geometry_channels', 4)
            qglobal_mix_channels = qglobal_conf.get('mix_channels', False)
            self.qglobal_lambda = qglobal_conf.get('lambda', 1.0)

        if self.fusion in ('qglobal', 'parallel'):
            self.qglobal_aggregator = QuaternionGlobalSetMixer(
                feature_channels=self.aggregator_conf.latent_size,
                geometry_channels=qglobal_geometry_channels,
                mix_channels=qglobal_mix_channels,
            ).to(device)

        if self.fusion == 'qweight':
            self.qweight_aggregator = QuaternionWeightFusor(
                feature_channels=self.aggregator_conf.latent_size,
                geometry_channels=4,
                activation='relu',
            ).to(device)

        '''
        这是为 ray_shared/ray_fdk/ray_depth 新增的代码。
        三种模式都使用同一个 RaySharedFusion，只改变权重定义：
            ray_shared：每条探测器射线共享一个学习权重；
            ray_fdk：在学习权重上乘 FDK 风格几何因子；
            ray_depth：增加低容量的深度修正。
        '''
        ray_modes = ('ray_shared', 'ray_fdk', 'ray_depth')
        if self.fusion in ray_modes:
            ray_conf = model_conf.get('ray_fusion', None)
            if ray_conf is None:
                ray_bins = 4096
                ray_hidden_channels = 32
                ray_depth_lambda = 0.1
                ray_fdk_sod = 1.0
            else:
                ray_bins = ray_conf.get('ray_bins', 4096)
                ray_hidden_channels = ray_conf.get('hidden_channels', 32)
                ray_depth_lambda = ray_conf.get('depth_lambda', 0.1)
                ray_fdk_sod = ray_conf.get('fdk_sod', 1.0)
            self.ray_fusion = RaySharedFusion(
                feature_channels=self.aggregator_conf.latent_size,
                geometry_channels=5 if self.fusion == 'ray_depth' else 4,
                mode=self.fusion,
                ray_bins=ray_bins,
                hidden_channels=ray_hidden_channels,
                depth_lambda=ray_depth_lambda,
                fdk_sod=ray_fdk_sod,
            ).to(device)

        if self.last_layer.act == 'ReLU':
            self.last_layer_act = nn.ReLU(inplace=True)
        elif self.last_layer.act == 'GELU':
            self.last_layer_act = nn.GELU()

    def forward(self, xyz_world):
        x,y,z = xyz_world.shape[:3]                                 # 下采样后的尺寸 [x,y,z]=[X/4,Y/4,Z/4]
        points = xyz_world.contiguous().reshape(-1,3)               # 所有点坐标
        point_chunk_size = int(os.environ.get('POINT_CHUNK_SIZE', '100000'))
        pnts_split = torch.split(points, point_chunk_size)          # 分块省显存
        h = []
        for pnts in pnts_split:
            # 原始代码：
            # with torch.autocast(device_type=xyz_world.device.type, enabled=False):
            #     latent = self.encoder.queryfeature(pnts)

            '''
            这是为 QuaternionGlobalSetMixer 新增的代码。
            qglobal/parallel 模式需要 queryfeature 同时返回：
                latent:   [nviews, C, npoints]
                geometry: [nviews, 4, npoints]
            其它模式继续使用原始的 latent 返回值。
            几何投影、grid_sample 和坐标计算仍保持 FP32。
            '''
            need_geometry = self.fusion in (
                'qglobal', 'parallel',
                'qweight',
                'ray_shared', 'ray_fdk', 'ray_depth',
            )
            include_depth = self.fusion == 'ray_depth'
            with torch.autocast(device_type=xyz_world.device.type, enabled=False):
                query_result = self.encoder.queryfeature(
                    pnts,
                    return_geometry=need_geometry,
                    include_depth=include_depth,
                )

            if need_geometry:
                latent, geometry = query_result
            else:
                latent = query_result
            if self.fusion=='max':
                h.append(torch.max(latent, dim=0)[0])               # ② 聚合多视角特征 [C, npts]
            elif self.fusion=='mean':
                h.append(torch.mean(latent, dim=0))                 # ② 聚合多视角特征 [C, npts]
            elif self.fusion == 'qglobal':
                h.append(
                    self.qglobal_aggregator(latent, geometry)
                )                                                   # 四元数全局关系聚合
            elif self.fusion == 'parallel':
                base_feat = self.aggregator(latent)                  # 原始 adafusor 分支
                qglobal_feat = self.qglobal_aggregator(
                    latent,
                    geometry,
                )                                                     # 四元数全局关系分支
                h.append(
                    base_feat + self.qglobal_lambda * qglobal_feat
                )                                                     # 并行残差融合
            elif self.fusion == 'qweight':
                h.append(
                    self.qweight_aggregator(latent, geometry)
                )                                                     # 四元数权重 MLP 聚合
            elif self.fusion in ('ray_shared', 'ray_fdk', 'ray_depth'):
                h.append(
                    self.ray_fusion(latent, geometry)
                )                                                     # 射线共享权重聚合
            else:
                h.append(self.aggregator(latent))                    # 原始 aggregator 在外层 autocast 中使用 AMP
            
        h = torch.cat(h,dim=1)
        outputs = h.reshape(1,-1,x,y,z)                             # ③ 低分辨率特征体积 [1, C, X/4, Y/4, Z/4]
        outputs = self.decoder(outputs)[0,0,:,:,:].transpose(0,2)   # align with ITK-SNAP display format。 这里实际上是拿到针对单个点的，从其在不同视角上的对应点的特征向量，这些特征向量是在维度上进行拼接的
                                                                    # ④ self.decoder(outputs)：★ decoder 3D 上采样 [1, 1, X, Y, Z]
                                                                    # [0,0,:,:,:].transpose(0,2)：⑤ 对齐 ITK-SNAP 显示格式
        outputs = self.last_layer_act(outputs)                      # ⑥ GELU/ReLU 激活 → 非负 μ
        return outputs.float()                                      # decoder 使用 AMP；输出转回 FP32 供 volume loss/rendering 使用
