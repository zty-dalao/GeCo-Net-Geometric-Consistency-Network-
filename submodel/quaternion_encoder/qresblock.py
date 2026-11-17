"""Reference quaternion residual blocks for 2-D NCHW feature maps.

Channels are packed as [r, i, j, k] groups.  The convolution uses the exact
Hamilton block structure, but currently expands the block into a real kernel
and calls ``torch.nn.functional.conv2d``.  This keeps the module easy to test;
a fused CUDA implementation can later replace ``HamiltonConv2d``.
"""

from __future__ import annotations

from typing import Literal, Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F


ReplaceMode = Literal["first", "second", "both", "none"]


def _check_quaternion_channels(channels: int, name: str) -> None:
    if channels <= 0 or channels % 4 != 0:
        raise ValueError(
            f"{name} must be a positive multiple of 4 for packed [r,i,j,k] "
            f"channels, got {channels}."
        )


class HamiltonConv2d(nn.Module):
    """Exact Hamilton-structured 2-D convolution in packed real channels."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        _check_quaternion_channels(in_channels, "in_channels")
        _check_quaternion_channels(out_channels, "out_channels")
        if isinstance(kernel_size, int):
            kh, kw = kernel_size, kernel_size
        else:
            kh, kw = kernel_size
        if kh <= 0 or kw <= 0:
            raise ValueError("kernel_size must be positive")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.padding = padding
        self.kernel_size = (kh, kw)
        qin, qout = in_channels // 4, out_channels // 4
        shape = (qout, qin, kh, kw)
        self.r_weight = nn.Parameter(torch.empty(shape))
        self.i_weight = nn.Parameter(torch.empty(shape))
        self.j_weight = nn.Parameter(torch.empty(shape))
        self.k_weight = nn.Parameter(torch.empty(shape))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for weight in (self.r_weight, self.i_weight, self.j_weight, self.k_weight):
            nn.init.kaiming_uniform_(weight, a=5**0.5)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def _expanded_weight(self) -> Tensor:
        r, i, j, k = self.r_weight, self.i_weight, self.j_weight, self.k_weight
        row_r = torch.cat((r, -i, -j, -k), dim=1)
        row_i = torch.cat((i, r, -k, j), dim=1)
        row_j = torch.cat((j, k, r, -i), dim=1)
        row_k = torch.cat((k, -j, i, r), dim=1)
        return torch.cat((row_r, row_i, row_j, row_k), dim=0)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4:
            raise ValueError(f"HamiltonConv2d expects [N,C,H,W], got {tuple(x.shape)}")
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, got {x.shape[1]}"
            )
        return F.conv2d(x, self._expanded_weight(), self.bias, self.stride, self.padding)


class QuaternionBatchNorm2d(nn.Module):
    """Practical BN for packed quaternion maps.

    The default componentwise mode applies one ``BatchNorm2d`` to the packed
    real channels.  It preserves shape and is inexpensive, but it is not a
    full 4x4 covariance-whitening quaternion BN.  Full whitening would add a
    costly covariance/eigendecomposition path and is intentionally not used
    in the first speed/regularization experiment.
    """

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = True,
        mode: str = "componentwise",
    ) -> None:
        super().__init__()
        _check_quaternion_channels(num_features, "num_features")
        if mode != "componentwise":
            raise NotImplementedError(
                "Only mode='componentwise' is implemented in this reference "
                "block; full quaternion covariance whitening is slower."
            )
        self.mode = mode
        self.bn = nn.BatchNorm2d(num_features, eps=eps, momentum=momentum, affine=affine)

    def forward(self, x: Tensor) -> Tensor:
        return self.bn(x)


class QuaternionReLU(nn.Module):
    """Componentwise ReLU over packed [r,i,j,k] channels."""

    def __init__(self, inplace: bool = False) -> None:
        super().__init__()
        self.relu = nn.ReLU(inplace=inplace)

    def forward(self, x: Tensor) -> Tensor:
        return self.relu(x)


class QuaternionModReLU(nn.Module):
    """Quaternion-aware modReLU that gates modulus and keeps direction."""

    def __init__(self, num_features: int, eps: float = 1e-6) -> None:
        super().__init__()
        _check_quaternion_channels(num_features, "num_features")
        self.num_quaternions = num_features // 4
        self.eps = eps
        self.bias = nn.Parameter(torch.zeros(self.num_quaternions))

    def forward(self, x: Tensor) -> Tensor:
        n, c, h, w = x.shape
        q = x.view(n, self.num_quaternions, 4, h, w)
        modulus = torch.sqrt(torch.sum(q * q, dim=2) + self.eps)
        gate = F.relu(modulus + self.bias.view(1, -1, 1, 1))
        q = q * (gate / (modulus + self.eps)).unsqueeze(2)
        return q.reshape(n, c, h, w)


def _make_activation(activation: str, channels: int) -> nn.Module:
    name = activation.lower()
    if name == "relu":
        return QuaternionReLU(inplace=False)
    if name == "modrelu":
        return QuaternionModReLU(channels)
    if name == "gelu":
        # Componentwise GELU matches the current ResEncoder activation.
        return nn.GELU()
    raise ValueError(f"Unsupported activation: {activation}")


class QuaternionBasicBlock(nn.Module):
    """BasicBlock with first/second/both convolution replacement options."""

    expansion = 1

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        replace: ReplaceMode = "both",
        activation: str = "gelu",
        quaternion_shortcut: bool = True,
        norm_layer: type[nn.Module] = nn.BatchNorm2d,
    ) -> None:
        super().__init__()
        if replace not in ("none", "first", "second", "both"):
            raise ValueError(f"Unknown replace mode: {replace}")
        self.replace = replace
        self.stride = stride

        def conv3x3(cin: int, cout: int, conv_stride: int, use_q: bool) -> nn.Module:
            if use_q:
                return HamiltonConv2d(cin, cout, kernel_size=3, stride=conv_stride, padding=1, bias=False)
            return nn.Conv2d(cin, cout, kernel_size=3, stride=conv_stride, padding=1, bias=False)

        self.conv1 = conv3x3(inplanes, planes, stride, replace in ("first", "both"))
        self.norm1 = QuaternionBatchNorm2d(planes) if replace in ("first", "both") else norm_layer(planes)
        self.act = _make_activation(activation, planes)
        self.conv2 = conv3x3(planes, planes, 1, replace in ("second", "both"))
        self.norm2 = QuaternionBatchNorm2d(planes) if replace in ("second", "both") else norm_layer(planes)

        if downsample is not None:
            self.downsample = downsample
        elif stride != 1 or inplanes != planes:
            if quaternion_shortcut and replace != "none":
                self.downsample = nn.Sequential(
                    HamiltonConv2d(inplanes, planes, kernel_size=1, stride=stride, padding=0, bias=False),
                    QuaternionBatchNorm2d(planes),
                )
            else:
                self.downsample = nn.Sequential(
                    nn.Conv2d(inplanes, planes, kernel_size=1, stride=stride, bias=False),
                    norm_layer(planes),
                )
        else:
            self.downsample = None

    def forward(self, x: Tensor) -> Tensor:
        identity = x
        out = self.conv1(x)
        out = self.norm1(out)
        out = self.act(out)
        out = self.conv2(out)
        out = self.norm2(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out = out + identity
        return self.act(out)


class FirstQuaternionBasicBlock(QuaternionBasicBlock):
    def __init__(self, *args, **kwargs):
        kwargs["replace"] = "first"
        super().__init__(*args, **kwargs)


class SecondQuaternionBasicBlock(QuaternionBasicBlock):
    def __init__(self, *args, **kwargs):
        kwargs["replace"] = "second"
        super().__init__(*args, **kwargs)


class FullQuaternionBasicBlock(QuaternionBasicBlock):
    def __init__(self, *args, **kwargs):
        kwargs["replace"] = "both"
        super().__init__(*args, **kwargs)


__all__ = [
    "HamiltonConv2d",
    "QuaternionBatchNorm2d",
    "QuaternionReLU",
    "QuaternionModReLU",
    "QuaternionBasicBlock",
    "FirstQuaternionBasicBlock",
    "SecondQuaternionBasicBlock",
    "FullQuaternionBasicBlock",
]
