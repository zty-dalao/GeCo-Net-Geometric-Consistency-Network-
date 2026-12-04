"""Stage A: a 3D VQ autoencoder trained on ground-truth volumes only.

This is the "clean codebook" stage discussed for the sparse-view CBCT project:
the codebook is learned from CT volumes, never from sparse-view projection
features, so it cannot absorb view-dependent artefacts.

Public pieces:

* :class:`~submodel.vqae.dwt3d.DWT3D` -- fixed db4 3D wavelet, 8 subbands.
* :class:`~submodel.vqae.encoder.VolumeEncoder3D` -- no-skip 3D encoder.
* :class:`~submodel.vqae.vq.VectorQuantizer` -- EMA codebook + dead-code restarts.
* :class:`~submodel.vqae.model.VQAutoEncoder` -- encoder + VQ + the project's
  existing ``models.SRGAN.generator`` as decoder.
"""

from .dataset import DentalPatchDataset, collate
from .dwt3d import DWT3D, db4_filters
from .encoder import ChannelBlock, DownBlock, ResBlock3D, SubbandNorm, VolumeEncoder3D
from .losses import ReconstructionLoss, SSIM3D
from .model import VQAutoEncoder, build_decoder
from .vq import VectorQuantizer, VQOutput

__all__ = [
    "DWT3D",
    "db4_filters",
    "VolumeEncoder3D",
    "ResBlock3D",
    "DownBlock",
    "ChannelBlock",
    "SubbandNorm",
    "VectorQuantizer",
    "VQOutput",
    "VQAutoEncoder",
    "build_decoder",
    "SSIM3D",
    "ReconstructionLoss",
    "DentalPatchDataset",
    "collate",
]
