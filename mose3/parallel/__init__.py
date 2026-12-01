"""Exact multi-GPU inference: the frames of a clip are split across GPUs, launched with torchrun."""

from .distributed import init_distributed

__all__ = ["init_distributed"]
