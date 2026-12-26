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
from submodel.ring_gnn import RingGNNFusion
from submodel.global_geometry import GlobalGeometryFusion
from submodel.interaction_decoder import InteractionDecoder

# ---------------------------------------------------------------------------
# dropout 相关工具
# ---------------------------------------------------------------------------
# 四个可插入 dropout 的位置：
#   encoder：2D 编码器输出的多尺度特征图（queryfeature 真正采样的那些）；
#   latent ：多视角聚合后的逐点特征 [C, N]，解码前的瓶颈；
#   volume ：reshape 后送入 3D 解码器的特征体 [1, C, X/s, Y/s, Z/s]；
#   decoder：3D 解码器残差块内部。
_DROPOUT_POSITIONS = ('encoder', 'latent', 'volume', 'decoder')


def parse_dropout_where(value):
    """把 ``dropout_where`` 配置解析成位置集合。

    支持 ``encoder,latent,volume,decoder`` 的任意子集（逗号或分号分隔），
    ``all`` 表示全部，``none`` / 空串 / None 表示关闭。非法取值直接报错，
    避免拼错参数时静默不生效。
    """
    if value is None:
        return frozenset()
    if isinstance(value, (list, tuple, set)):
        raw = [str(item) for item in value]
    else:
        raw = str(value).replace(';', ',').split(',')
    items = {item.strip().lower() for item in raw if item.strip()}

    if not items or items == {'none'}:
        return frozenset()
    if 'none' in items:
        raise ValueError(
            f"dropout_where='none' cannot be combined with other positions, got {sorted(items)}"
        )
    if 'all' in items:
        return frozenset(_DROPOUT_POSITIONS)

    unknown = sorted(items - set(_DROPOUT_POSITIONS))
    if unknown:
        raise ValueError(
            f"Unknown dropout_where position(s) {unknown}; "
            f"choose from {', '.join(_DROPOUT_POSITIONS)}, 'all', or 'none'."
        )
    return frozenset(items)


def _set_conf(conf, key, value):
    """同时兼容 pyhocon 的 ConfigTree 与普通 dict 的写配置工具。"""
    try:
        conf.put(key, value)
    except AttributeError:
        conf[key] = value


# Main Model
class model(nn.Module):
    def __init__(self, model_conf=None, device=None):
        super(model, self).__init__()
        self.device = device
        self.encoder_conf = model_conf['encoder']
        self.decoder_conf = model_conf['SRGAN.generator']
        self.last_layer = model_conf['last_layer']
        self.fusion = model_conf['fusion']

        '''
        这是为 dropout 新增的代码。

        由 --dropout / --dropout_where 控制，默认 0.0 / latent，即完全关闭。
        dropout rate <= 0 或位置未选中时，对应模块一律退化成 nn.Identity，
        因此不会引入任何参数，state_dict 与改动前完全一致，旧 checkpoint 可直接加载。
        encoder / decoder 的内部实现需要在自己的构造函数里读取该值，
        所以这里把最终生效的 rate 写回它们的配置；未选中的位置写 0.0。
        '''
        raw_dropout = model_conf.get('dropout', 0.0)
        self.dropout_rate = float(0.0 if raw_dropout is None else raw_dropout)
        if not 0.0 <= self.dropout_rate < 1.0:
            raise ValueError(
                f"model.dropout must be in [0, 1), got {self.dropout_rate}"
            )
        # 先无条件解析一次，保证拼错的 dropout_where 一定报错；
        # rate<=0 时再把位置集合清空，让所有插入点退化成 nn.Identity。
        dropout_where = parse_dropout_where(model_conf.get('dropout_where', 'latent'))
        self.dropout_where = dropout_where if self.dropout_rate > 0 else frozenset()
        self.dropout_latent = (
            nn.Dropout(self.dropout_rate) if 'latent' in self.dropout_where else nn.Identity()
        )
        self.dropout_volume = (
            nn.Dropout3d(self.dropout_rate) if 'volume' in self.dropout_where else nn.Identity()
        )
        _set_conf(
            self.encoder_conf, 'dropout',
            self.dropout_rate if 'encoder' in self.dropout_where else 0.0,
        )
        _set_conf(
            self.decoder_conf, 'dropout',
            self.dropout_rate if 'decoder' in self.dropout_where else 0.0,
        )
        # ``encoder.arch=qtail`` selects the tail-only full-QBlock Encoder.
        # Otherwise retain the existing q_variant/original selection.
        encoder_arch = self.encoder_conf.get('arch', 'standard')
        from submodel.wavelet_preprocess.args import LEGACY_B0
        self.projection_name = model_conf.get('wavelet_transform_module_name', 'sample')
        projection_conf = dict(model_conf.get('projection', {}))
        restore = projection_conf.pop('restore_resolution', True)
        if encoder_arch in LEGACY_B0:
            restore = LEGACY_B0[encoder_arch]
            encoder_arch = 'efficientvit_b0'
            _set_conf(self.encoder_conf, 'arch', encoder_arch)
        # A standalone projection stage owns DWT/QWT and resizing; B0 only
        # receives prepared images. Keep old standard/sample behavior loadable.
        self.projection_preprocessor = None
        custom_dwt = self.projection_name == 'sample' and any(
            projection_conf.get(k,v) != v for k,v in dict(wavelet='db4',level=1,mode='symmetric').items())
        if encoder_arch != 'native_wavelet' and (encoder_arch in ('efficientvit_b0', 'detail_downsample')
                                                or not restore or self.projection_name == 'none' or custom_dwt):
            from submodel.wavelet_preprocess.projection import ProjectionPreprocessor
            self.projection_preprocessor = ProjectionPreprocessor(
                name=self.projection_name, restore_resolution=restore, **projection_conf).to(device)
            _set_conf(self.encoder_conf, 'dim_in', self.projection_preprocessor.channels)
        if encoder_arch == 'detail_downsample':
            from submodel.detail_downsample_encoder import DetailDownsampleEncoder
            self.encoder = DetailDownsampleEncoder(self.encoder_conf).to(device)
        elif encoder_arch == 'efficientvit_b0':
            # B0: C0 is adapted 8->16 before sampling; five scales total 256 channels.
            from submodel.efficientvit_encoder import EfficientViTB0Encoder
            if self.decoder_conf.inplanes != 256 or model_conf['aggregator'].latent_size != 256:
                raise ValueError('EfficientViT-B0 requires a 256-channel aggregator and decoder')
            self.encoder = EfficientViTB0Encoder(self.encoder_conf).to(device)
        elif encoder_arch == 'native_wavelet':
            from submodel.native_wavelet_encoder import NativeWaveletEncoder
            self.encoder = NativeWaveletEncoder(
                self.encoder_conf, model_conf['native_wavelet']).to(device)
        elif encoder_arch == 'qtail':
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
        self.scheduled = bool(self.decoder_conf.get('interaction_insert', []) or
                              self.decoder_conf.get('interaction_replace', []))
        if self.scheduled and decoder_arch != 'standard':
            raise ValueError('interaction positions require --decoder_arch standard')
        self.native_encoder_config = getattr(self.encoder, 'native_config', {})
        if self.projection_preprocessor is not None:
            self.native_encoder_config = dict(encoder=self.native_encoder_config or
                dict(arch=encoder_arch,dim_in=self.encoder_conf.dim_in),
                projection=self.projection_preprocessor.config, version=2)
        self.interaction = decoder_arch == 'interaction'
        if self.fusion == 'identity' and not self.interaction:
            raise ValueError('--fusion identity requires --decoder_arch interaction')
        if self.interaction:
            if self.fusion not in (*GlobalGeometryFusion.modes, 'identity'):
                raise ValueError('interaction requires --fusion identity, gg_channel, gg_film or gg_dynamic')
            if model_conf.get('vq_fusion.enabled', False):
                raise ValueError('interaction has no VQ residual block insertion point')
            self.decoder = InteractionDecoder(self.decoder_conf).to(device)
        else:
            self.decoder = (SPADEGenerator3d(self.decoder_conf)
                            if decoder_arch == 'spade' else generator(self.decoder_conf)).to(device)

        # 冻结 VQ-AE 码本支路：默认关闭，原层名称及旧 checkpoint 键不变。
        self.vq_config = dict(model_conf.get('vq_fusion', {}))
        self.vq_fusion = None
        if self.vq_config.get('enabled', False):
            from submodel.vqae_fusion import FrozenVQResidualFusion
            if self.decoder.scale != 4:
                raise ValueError('VQ fusion requires decoder scale=4')
            self.vq_fusion = FrozenVQResidualFusion(
                self.vq_config, channels=self.decoder_conf.inplanes).to(device)
            if self.vq_fusion.after_block > self.decoder_conf.res_blk_num:
                raise ValueError('vq_after_block exceeds decoder residual block count')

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
        self.ring_gnn = None
        self.global_geometry = None
        if self.fusion in GlobalGeometryFusion.modes:
            self.global_geometry = GlobalGeometryFusion(
                self.aggregator_conf.latent_size, self.fusion, keep_views=self.interaction).to(device)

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

        if self.fusion == 'ring_gnn':
            ring_conf = model_conf.get('ring_gnn', {})
            self.ring_gnn = RingGNNFusion(
                feature_channels=self.aggregator_conf.latent_size,
                hidden_channels=int(ring_conf.get('hidden_channels', 64)),
                layers=int(ring_conf.get('layers', 2)),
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

    def preprocess_projections(self, images):
        if self.projection_preprocessor is not None:
            prepared, geometry = self.projection_preprocessor(images)
            if hasattr(self.encoder, 'set_projection_geometry'):
                self.encoder.set_projection_geometry(geometry)
            else:
                self.encoder.projection_geometry = geometry
            return prepared
        if hasattr(self.encoder, 'preprocess_projections'):
            return self.encoder.preprocess_projections(images)
        if self.projection_name == 'none':
            return images
        if self.projection_name == 'QWT':
            if not hasattr(self, '_legacy_qwt'):
                from submodel.QWT.quave_to_real import QUAVEToRealChannels
                self._legacy_qwt = QUAVEToRealChannels(device=images.device)
            return self._legacy_qwt(images)
        from submodel.wavelet_preprocess.wavelet_process import real_value_wavelet_transformer
        return real_value_wavelet_transformer(images)

    def forward(self, xyz_world):
        x,y,z = xyz_world.shape[:3]                                 # 下采样后的尺寸 [x,y,z]=[X/4,Y/4,Z/4]
        points = xyz_world.contiguous().reshape(-1,3)               # 所有点坐标
        point_chunk_size = int(os.environ.get('POINT_CHUNK_SIZE', '100000'))
        pnts_split = torch.split(points, point_chunk_size)          # 分块省显存
        h = []
        if self.scheduled:
            observations = []
            sources = self.encoder.poses[:, :3].float()
            order = torch.atan2(sources[:, 1], sources[:, 0]).argsort()
        ring_context = (self.ring_gnn.encode_context(self.encoder.latent_list[-1])
                        if self.fusion == 'ring_gnn' else None)
        context = (self.global_geometry.encode_context(self.encoder.latent_list)
                   if self.global_geometry is not None else None)
        if self.interaction:
            outputs = self.decoder(self.encoder, self.global_geometry, context, xyz_world,
                                   point_chunk_size, self.dropout_latent, self.dropout_volume)
            return self.last_layer_act(outputs[0, 0].transpose(0, 2)).float()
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
                'ray_shared', 'ray_fdk', 'ray_depth', 'ring_gnn',
            )
            fusion_depth = self.fusion in ('ray_depth', 'ring_gnn') or self.global_geometry is not None
            include_depth = fusion_depth or self.scheduled
            need_geometry = need_geometry or include_depth
            with torch.autocast(device_type=xyz_world.device.type, enabled=False):
                query_result = self.encoder.queryfeature(
                    pnts,
                    return_geometry=need_geometry,
                    include_depth=include_depth,
                )

            if need_geometry:
                latent, geometry = query_result
                if self.scheduled:
                    direction = torch.nn.functional.normalize(
                        pnts.float()[None] - sources[:, None], dim=-1)
                    geom = torch.cat((geometry.transpose(1, 2).float(), direction), dim=-1)
                    observations.append((latent.transpose(1, 2)[order], geom[order]))
                    if not fusion_depth:
                        geometry = geometry[:, :4]
            else:
                latent = query_result
            if self.global_geometry is not None:
                h.append(self.global_geometry(latent, geometry, context))
            elif self.fusion=='max':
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
            elif self.fusion == 'ring_gnn':
                h.append(self.ring_gnn(latent, geometry, self.encoder.poses[:, :3],
                                       pnts, ring_context))
            elif self.fusion in ('ray_shared', 'ray_fdk', 'ray_depth'):
                h.append(
                    self.ray_fusion(latent, geometry)
                )                                                     # 射线共享权重聚合
            else:
                h.append(self.aggregator(latent))                    # 原始 aggregator 在外层 autocast 中使用 AMP
            
        h = torch.cat(h,dim=1)
        h = self.dropout_latent(h)                                  # 正则化：多视角聚合后的逐点特征 [C, N]
        outputs = h.reshape(1,-1,x,y,z)                             # ③ 低分辨率特征体积 [1, C, X/4, Y/4, Z/4]
        outputs = self.dropout_volume(outputs)                      # 正则化：送入 3D 解码器的特征体
        if self.scheduled:
            outputs = self.decoder(outputs, observations=observations,
                                   feature_modifier=self.vq_fusion,
                                   after_block=self.vq_fusion.after_block if self.vq_fusion else None)
        elif self.vq_fusion is None:
            outputs = self.decoder(outputs)
        else:
            outputs = self.decoder(outputs, feature_modifier=self.vq_fusion,
                                   after_block=self.vq_fusion.after_block)
        outputs = outputs[0,0,:,:,:].transpose(0,2)   # XYZ decoder features -> ZYX GT/ITK volume
                                                                    # ④ self.decoder(outputs)：★ decoder 3D 上采样 [1, 1, X, Y, Z]
                                                                    # [0,0,:,:,:].transpose(0,2)：⑤ 对齐 ITK-SNAP 显示格式
        outputs = self.last_layer_act(outputs)                      # ⑥ GELU/ReLU 激活 → 非负 μ
        return outputs.float()                                      # decoder 使用 AMP；输出转回 FP32 供 volume loss/rendering 使用
