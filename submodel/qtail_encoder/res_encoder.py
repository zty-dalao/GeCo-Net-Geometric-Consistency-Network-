"""Replace the last BasicBlock of selected Encoder stages with full QBlocks."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor, nn

from models.ResEncoder import BasicBlock, ResEncoder as _RealResEncoder
from submodel.quaternion_encoder.qresblock import (
    HamiltonConv2d,
    QuaternionBatchNorm2d,
    _make_activation,
)


class FullQuaternionBasicBlock(nn.Module):
    """BasicBlock whose two 3x3 convolutions are Hamilton QConvs.

    The 4x4 Hamilton matrix is a channel-wise structure at every spatial
    location of the 3x3 kernel.  The shortcut remains real-valued so that
    stride/channel transitions keep the original ResNet behavior.
    """

    expansion = 1

    def __init__(
        self,
        inplanes: int,
        planes: int,
        activation: str = "GELU",
        stride: int = 1,
        downsample: nn.Module | None = None,
        norm_layer: type[nn.Module] = nn.BatchNorm2d,
    ) -> None:
        super().__init__()
        if inplanes % 4 != 0 or planes % 4 != 0:
            raise ValueError(
                "FullQuaternionBasicBlock requires channel counts divisible by 4; "
                f"got inplanes={inplanes}, planes={planes}"
            )
        self.stride = stride
        self.conv1 = HamiltonConv2d(inplanes, planes, kernel_size=3, stride=stride, padding=1)
        self.norm1 = QuaternionBatchNorm2d(planes)
        self.act = _make_activation(str(activation).lower(), planes)
        self.conv2 = HamiltonConv2d(planes, planes, kernel_size=3, stride=1, padding=1)
        self.norm2 = QuaternionBatchNorm2d(planes)
        self.downsample = downsample

        if self.downsample is None and (stride != 1 or inplanes != planes):
            self.downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes, kernel_size=1, stride=stride, bias=False),
                norm_layer(planes),
            )

    def forward(self, x: Tensor) -> Tensor:
        identity = x
        out = self.conv1(x)
        out = self.norm1(out)
        out = self.act(out)
        out = self.conv2(out)
        out = self.norm2(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.act(out + identity)


class QTailResEncoder(_RealResEncoder):
    """Original Encoder with tail QBlocks in selected stages.

    ``tail_layers=[1,2,3]`` replaces ``layer1[-1]``, ``layer2[-1]`` and
    ``layer3[-1]``.  The selected blocks are full QBlocks: both 3x3 convolutions
    are Hamilton structured.  The first convolution/stem and all unselected
    blocks remain real-valued.
    """

    def __init__(self, conf: Any, tail_layers: int | Sequence[int] | str | None = None):
        super().__init__(conf)
        if tail_layers is None:
            tail_layers = self._get_optional(conf, "qtail_layers", [])
        self.tail_layers = self._parse_layers(tail_layers)
        for stage_index in self.tail_layers:
            self._replace_last_block(stage_index)

    @staticmethod
    def _get_optional(conf: Any, name: str, default: Any) -> Any:
        try:
            return conf.get(name, default)
        except AttributeError:
            return getattr(conf, name, default)

    @staticmethod
    def _parse_layers(value: int | Sequence[int] | str | None) -> tuple[int, ...]:
        if value is None:
            return ()
        if isinstance(value, str):
            raw = [v.strip() for v in value.split(",") if v.strip()]
        elif isinstance(value, int):
            raw = [] if value == 0 else [value]
        else:
            raw = []
            for item in value:
                if isinstance(item, str):
                    raw.extend(part.strip() for part in item.split(",") if part.strip())
                else:
                    raw.append(item)
        layers = tuple(sorted({int(v) for v in raw}))
        invalid = [v for v in layers if v not in (1, 2, 3)]
        if invalid:
            raise ValueError(f"qtail_layers must contain only 1, 2, or 3, got {invalid}")
        return layers

    def _replace_last_block(self, stage_index: int) -> None:
        stage = getattr(self.model, f"layer{stage_index}")
        old_block = stage[-1]
        if not isinstance(old_block, BasicBlock):
            raise TypeError(
                "QTailResEncoder currently supports BasicBlock stages only; "
                f"layer{stage_index}[-1] is {type(old_block).__name__}"
            )
        stage[-1] = FullQuaternionBasicBlock(
            inplanes=old_block.conv1.in_channels,
            planes=old_block.conv1.out_channels,
            activation=str(self.activation),
            stride=old_block.stride,
            downsample=old_block.downsample,
            norm_layer=type(old_block.norm1),
        )


ResEncoder = QTailResEncoder

__all__ = ["FullQuaternionBasicBlock", "QTailResEncoder", "ResEncoder"]
