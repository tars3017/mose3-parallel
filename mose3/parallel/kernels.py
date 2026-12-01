"""Faster kernels for MoSE3, equal to the original arithmetic up to floating-point rounding.

Under bf16 autocast every linear layer casts its float32 weight to bf16 on every call; the parts that run under
autocast keep their weights in bf16 instead.
"""

import torch
from torch import nn


def _parts_under_autocast(model):
    base = model.base
    return [base.encoder, base.decoder, model.tracking_blocks, base.camera_decoder, base.point_decoder,
            base.conf_decoder, model.track_decoder, model.rigid_decoder]


def use_fast_kernels(model):
    """Switches the parts of `model` that run under bf16 autocast to bf16 weights.

    The pixel heads, which run in float32, are left unchanged. Returns `model`.
    """
    for part in _parts_under_autocast(model):
        for module in part.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                module.weight.data = module.weight.data.to(torch.bfloat16)
                if module.bias is not None:
                    module.bias.data = module.bias.data.to(torch.bfloat16)
    return model
