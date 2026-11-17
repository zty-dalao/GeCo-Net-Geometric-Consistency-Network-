"""Configurable quaternion residual Encoder.

This module keeps the original ``models.ResEncoder.ResEncoder`` data flow and
multi-scale feature sampling, but allows selected residual stages to use the
quaternion BasicBlock implementation from ``submodel.quaternion_encoder``.

Examples
--------
    # Only layer 1 uses quaternion blocks; replace the first conv in each block.
    encoder = ResEncoder(conf, layer=1, blocktype=1)

    # Layers 1 and 2 use quaternion blocks; replace both convs in each block.
    encoder = ResEncoder(conf, layer=[1, 2], blocktype=3)

``layer`` accepts an integer, a sequence of integers, or a comma-separated
string such as ``"1,2"``.  ``blocktype`` is 1 (first conv), 2 (second conv),
or 3 (both convs).  ``layer=0`` or an empty sequence leaves the original
real-valued Encoder unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from models.ResEncoder import BasicBlock, ResEncoder as _RealResEncoder
from submodel.quaternion_encoder import QuaternionBasicBlock


class ResEncoder(_RealResEncoder):
    """Original projection Encoder with selectable quaternion stages."""

    def __init__(self, conf: Any, layer: int | Sequence[int] | str = 0, blocktype: int = 0):
        super().__init__(conf)

        # Optional config fields are supported without changing train.conf.
        # Explicit constructor arguments take precedence over these defaults.
        if layer == 0 and hasattr(conf, "q_layers"):
            layer = conf.q_layers
        if blocktype == 0 and hasattr(conf, "q_blocktype"):
            blocktype = conf.q_blocktype

        self.q_layers = self._parse_layers(layer)
        self.q_blocktype = self._parse_blocktype(blocktype)
        if self.q_layers and self.q_blocktype:
            self._replace_selected_layers()

    @staticmethod
    def _parse_layers(layer: int | Sequence[int] | str | None) -> tuple[int, ...]:
        if layer is None:
            return ()
        if isinstance(layer, str):
            text = layer.strip()
            if not text or text == "0":
                return ()
            raw_layers = [part.strip() for part in text.split(",") if part.strip()]
        elif isinstance(layer, int):
            raw_layers = [] if layer == 0 else [layer]
        else:
            raw_layers = list(layer)

        parsed = sorted({int(value) for value in raw_layers})
        invalid = [value for value in parsed if value not in (1, 2, 3, 4)]
        if invalid:
            raise ValueError(f"layer must contain only stage numbers 1..4, got {invalid}")
        return tuple(parsed)

    @staticmethod
    def _parse_blocktype(blocktype: int | str | None) -> int:
        if blocktype is None or blocktype == 0 or blocktype == "0":
            return 0
        try:
            parsed = int(blocktype)
        except (TypeError, ValueError) as exc:
            raise ValueError("blocktype must be 0, 1, 2, or 3") from exc
        if parsed not in (1, 2, 3):
            raise ValueError(f"blocktype must be 0, 1, 2, or 3, got {parsed}")
        return parsed

    def _replace_selected_layers(self) -> None:
        replace_mode = {1: "first", 2: "second", 3: "both"}[self.q_blocktype]
        activation = str(getattr(self, "activation", "GELU")).lower()

        for stage_index in self.q_layers:
            stage = getattr(self.model, f"layer{stage_index}")
            for block_index, old_block in enumerate(stage):
                if not isinstance(old_block, BasicBlock):
                    raise TypeError(
                        "encoder1 currently replaces BasicBlock stages only; "
                        f"layer{stage_index}[{block_index}] is {type(old_block).__name__}"
                    )

                # Preserve the original block's shape transition and shortcut.
                # The first block of layer2/3/4 carries stride=2; its real 1x1
                # projection remains unchanged so this ablation changes only the
                # two 3x3 convolutions.
                replacement = QuaternionBasicBlock(
                    inplanes=old_block.conv1.in_channels,
                    planes=old_block.conv1.out_channels,
                    stride=old_block.stride,
                    downsample=old_block.downsample,
                    replace=replace_mode,
                    activation=activation,
                    quaternion_shortcut=False,
                    norm_layer=type(old_block.norm1),
                )
                stage[block_index] = replacement

    def count_quaternion_blocks(self) -> int:
        """Return the number of residual blocks replaced by this Encoder."""
        return sum(len(getattr(self.model, f"layer{stage}")) for stage in self.q_layers)


# A descriptive alias for callers that want to distinguish this variant from
# the original models.ResEncoder.ResEncoder class.
Encoder1 = ResEncoder


__all__ = ["ResEncoder", "Encoder1"]
