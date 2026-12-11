"""Pure multi-scale B0 Encoder; projection preprocessing lives outside it."""
import torch
from torch import nn

from .backbone_b0 import efficientvit_backbone_b0
from submodel.wavelet_preprocess.geometry import sampling_grid, query_projection_features

ARCHITECTURES = ('efficientvit_b0',)


class EfficientViTB0Encoder(nn.Module):
    """Prepared [V,C,H,W] -> five maps -> queried [V,256,N].

    C=1 for grayscale, C=4 for sample/QWT. No wavelet or resize operation is
    selected/performed here. The main model supplies pixel-lattice metadata.
    """
    def __init__(self, conf):
        super().__init__()
        self.arch = conf.get('arch', 'efficientvit_b0')
        self.dim_in = int(conf.get('dim_in', 4))
        if self.arch != 'efficientvit_b0' or self.dim_in not in (1,4):
            raise ValueError('B0 requires arch=efficientvit_b0 and dim_in=1 or 4')
        if int(conf.get('latent_size',256)) != 256:
            raise ValueError('B0 multi-scale query outputs 256 channels')
        if int(conf.get('q_variant',1)) != 1 or conf.get('qtail_layers',[]):
            raise ValueError('B0 does not use ResNet QBlock replacements')
        dropout = float(conf.get('dropout',0.) or 0.)
        if not 0<=dropout<1:
            raise ValueError('Encoder dropout must be in [0,1)')
        self.backbone = efficientvit_backbone_b0(in_channels=self.dim_in)
        self.adapt_stem = nn.Conv2d(8,16,1)
        self.dropout = nn.Dropout(dropout) if dropout else nn.Identity()
        self.feature_channels = (16,16,32,64,128)
        self.feature_strides = (2,4,8,16,32)
        self.latent_size = 256
        self.projection_geometry = None
        self.latent_list = None
        self.poses = None
        self.native_config = dict(arch=self.arch,backbone='efficientvit_b0',version=2,
                                  dim_in=self.dim_in,sampling='filter_support_centers_v1',stem_adapter='8_to_16')

    def set_projection_geometry(self, geometry):
        self.projection_geometry = geometry
        self.detector_hw = geometry['detector_hw']
        self.encoder_hw = geometry['image_hw']
        self.origin_yx = geometry['origin_yx']
        self.pitch_yx = geometry['pitch_yx']
        self.latent_list = None

    def forward(self, x, poses):
        if self.projection_geometry is None:
            raise RuntimeError('Supply projection geometry before B0 encoding (main_model.preprocess_projections)')
        if (x.ndim!=4 or x.shape[1]!=self.dim_in or tuple(x.shape[-2:])!=self.encoder_hw
                or poses.shape!=(x.shape[0],12)):
            raise ValueError('B0 input must match configured channels, image size and poses [V,12]')
        maps = self.backbone(x)
        self.latent_list = [self.dropout(self.adapt_stem(maps['stage0']))]
        self.latent_list.extend(self.dropout(maps[f'stage{i}']) for i in range(1,5))
        self.poses = poses
        self.num_view = x.shape[0]
        self.image_shape = torch.tensor(self.detector_hw[::-1],device=x.device)

    def sampling_grid(self, u, v, feature_hw, stride):
        return sampling_grid(u,v,feature_hw,self.origin_yx,self.pitch_yx,stride)

    def queryfeature(self, xyz, return_geometry=False, include_depth=False):
        if self.latent_list is None:
            raise RuntimeError('Encode projections before querying B0 features')
        return query_projection_features(self.latent_list,self.poses,xyz,self.projection_geometry,
                                         self.feature_strides,return_geometry,include_depth)
