"""Exact multi-GPU inference: the frames of a clip are split across GPUs, launched with torchrun."""

from .attention import ring_attention
from .distributed import init_distributed

__all__ = ["init_distributed", "ring_attention"]
