"""Faster kernels for MoSE3, equal to the original arithmetic up to floating-point rounding.

Under bf16 autocast every linear layer casts its float32 weight to bf16 on every call; the parts that run under
autocast keep their weights in bf16 instead. Each MLP's first product is followed by a separate GELU pass over its
four times wider output; `LinearGELU` adds the bias and applies the exact (erf) GELU in the product's epilogue, on
the float32 accumulator, so that output is written once (and rounded once instead of twice).
"""

import torch
import triton
import triton.language as tl
from torch import nn

from ..models.dinov2.layers.mlp import Mlp


@triton.autotune(
    configs=[triton.Config({"BLOCK_M": block_m, "BLOCK_N": block_n, "BLOCK_K": block_k}, num_stages=stages,
                           num_warps=warps)
             for block_m, block_n, block_k, stages, warps in ((128, 128, 32, 4, 8), (128, 128, 64, 3, 8),
                                                              (128, 256, 32, 3, 8), (256, 128, 32, 3, 8),
                                                              (128, 64, 64, 4, 4), (64, 128, 64, 4, 4))],
    key=["M", "N", "K"])
@triton.jit
def _linear_gelu_kernel(x_ptr, w_ptr, b_ptr, out_ptr, M, N, K, stride_xm, stride_wn, stride_om,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    inner = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        x = tl.load(x_ptr + rows[:, None] * stride_xm + (k0 + inner)[None, :],
                    mask=(rows[:, None] < M) & ((k0 + inner)[None, :] < K), other=0.0)
        w = tl.load(w_ptr + cols[None, :] * stride_wn + (k0 + inner)[:, None],
                    mask=(cols[None, :] < N) & ((k0 + inner)[:, None] < K), other=0.0)
        acc = tl.dot(x, w, acc)
    acc += tl.load(b_ptr + cols, mask=cols < N, other=0.0).to(tl.float32)[None, :]
    gelu = 0.5 * acc * (1.0 + tl.math.erf(acc * 0.7071067811865476))
    tl.store(out_ptr + rows[:, None] * stride_om + cols[None, :], gelu.to(out_ptr.dtype.element_ty),
             mask=(rows[:, None] < M) & (cols[None, :] < N))


def linear_gelu(x, weight, bias):
    """Returns GELU(x @ weight.T + bias) in bf16 for bf16 x [rows, in], weight [out, in] and bias [out]."""
    M, K = x.shape
    N = weight.shape[0]
    out = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), triton.cdiv(N, meta["BLOCK_N"]))
    _linear_gelu_kernel[grid](x, weight, bias, out, M, N, K, x.stride(0), weight.stride(0), out.stride(0))
    return out


class LinearGELU(nn.Module):
    """A linear layer followed by the exact GELU, as one kernel; for layers that run under bf16 autocast."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        self.linear = linear

    def forward(self, x):
        shape = x.shape
        bf16 = torch.bfloat16
        out = linear_gelu(x.reshape(-1, shape[-1]).to(bf16), self.linear.weight.to(bf16),
                          self.linear.bias.to(bf16))
        return out.reshape(*shape[:-1], out.shape[-1])


def _parts_under_autocast(model):
    base = model.base
    return [base.encoder, base.decoder, model.tracking_blocks, base.camera_decoder, base.point_decoder,
            base.conf_decoder, model.track_decoder, model.rigid_decoder]


def use_fast_kernels(model):
    """Switches the parts of `model` that run under bf16 autocast to bf16 weights and fused MLP kernels.

    The pixel heads, which run in float32, are left unchanged. Returns `model`.
    """
    for part in _parts_under_autocast(model):
        mlps = [module for module in part.modules() if isinstance(module, Mlp) and isinstance(module.act, nn.GELU)
                and module.act.approximate == "none" and module.fc1.bias is not None]
        for mlp in mlps:
            mlp.fc1, mlp.act = LinearGELU(mlp.fc1), nn.Identity()
        for module in part.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                module.weight.data = module.weight.data.to(torch.bfloat16)
                if module.bias is not None:
                    module.bias.data = module.bias.data.to(torch.bfloat16)
    return model
