"""ResNet Encoder with a full-resolution stem and aligned multiscale queries."""

from models.ResEncoder import ResEncoder
from submodel.wavelet_preprocess.geometry import query_projection_features


class DetailDownsampleEncoder(ResEncoder):
    """Keep the stem detail map; pool once before layer1 and query each lattice."""

    def __init__(self, conf):
        if int(conf.num_layers) != 4:
            raise ValueError('detail_downsample requires four ResNet stages')
        if conf.block != 'BasicBlock':
            raise ValueError('detail_downsample currently supports BasicBlock only')
        if int(conf.get('q_variant', 1)) != 1 or conf.get('qtail_layers', []):
            raise ValueError('detail_downsample does not use QConv/QTail replacements')
        super().__init__(conf)
        # The original ResNet already has a 3x3/stride-2 pool between stem
        # and layer1. The stem is cached before pooling by ResEncoder.forward.
        self.use_first_pool = True
        # Offset the early pool by keeping layer4 at layer3's resolution.
        # The channel-changing shortcut remains a 1x1 projection with stride 1.
        last_first = self.model.layer4[0]
        last_first.conv1.stride = (1, 1)
        last_first.downsample[0].stride = (1, 1)
        last_first.stride = 1
        self.feature_strides = (1, 2, 4, 8, 8)
        self.projection_geometry = None
        self.native_config = dict(arch='detail_downsample', version=2,
                                  strides=self.feature_strides, dim_in=self.dim_in)

    def set_projection_geometry(self, geometry):
        self.projection_geometry = geometry
        self.detector_hw = geometry['detector_hw']
        self.encoder_hw = geometry['image_hw']
        self.latent_list = None

    def forward(self, x, poses):
        if self.projection_geometry is None:
            raise RuntimeError('Call set_projection_geometry before encoding')
        if tuple(x.shape[-2:]) != self.encoder_hw or x.shape[1] != self.dim_in:
            raise ValueError('Image shape/channels differ from projection geometry')
        return super().forward(x, poses)

    def queryfeature(self, xyz, return_geometry=False, include_depth=False):
        if self.latent_list is None:
            raise RuntimeError('Encode projections before querying features')
        if len(self.latent_list) != len(self.feature_strides):
            raise RuntimeError('Expected five feature scales')
        return query_projection_features(
            self.latent_list, self.poses, xyz, self.projection_geometry,
            self.feature_strides, return_geometry, include_depth,
        )
