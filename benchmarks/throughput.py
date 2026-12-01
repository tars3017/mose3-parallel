"""Achieved throughput of the network's attention and matrix-product kernels on one GPU, as a share of the GPU's dense
bf16 tensor-core peak.

One window of --window frames of a stream clip (the newest frame is the query) runs through the network under bf16
autocast, as inference.py, for each of --methods, built as methods.py builds them: `released` (eager) and `compiled`
(every transformer block compiled). After --warmup untimed calls the window is timed (median of --repeats calls) and
profiled once with the PyTorch profiler, and every GPU kernel is put into a class by its name:

    attention    FlashAttention and the other fused attention kernels
    matrix       matrix products: cuBLAS and CUTLASS kernels, and the Triton templates torch.compile tunes
    generated    the other kernels torch.compile generates (fused pointwise and normalization code)
    norm         layer norms
    elementwise  pointwise operations, copies, concatenations and reductions
    convolution  the image encoder's patch embedding
    other        everything else

The operations are counted in one eager pass over the same window, from the shapes of every call: 4 x queries x keys
x head size per attention head and sequence (attention across frames, MoSE3.cross_frame_attention_layers, and within
a frame), and 2 x rows x inputs x outputs per linear layer. A class's achieved FLOP/s is its operations over its
kernel time. The SE(3) fit runs after the network and is measured by fit.py.

    python benchmarks/throughput.py --ckpt ckpt --peak-tflops 181.05

Writes OUT/result.json and prints the kernel time per class and the achieved throughput of attention and matrix
products.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn

import common
from methods import METHODS
from mose3.models.layers.attention import FlashAttention
from skippable import observed_attention

L40_BF16_DENSE_TFLOPS = 181.05      # NVIDIA L40 datasheet: bf16 tensor cores, float32 accumulation, no sparsity
NETWORK_METHODS = ("released", "compiled")  # the one-GPU methods whose networks differ; compiled_fit's is compiled's
FLOPS_PER_MULTIPLY_ADD = 2
PRODUCTS_PER_ATTENTION = 2          # the scores q k, then the weighted sum of the values
TERA = 1e12
MS_PER_S = 1e3
US_PER_MS = 1e3                     # the profiler reports kernel times in microseconds
# torch.compile names its Triton kernels triton_<kind>_...; kind "tem" marks the matrix-product templates it tunes.
TEMPLATE_PREFIX = "triton_tem"
GENERATED_PREFIX = "triton_"
# Kernel classes by name, checked in order: attention first, as some attention kernels are CUTLASS kernels, and
# convolution before matrix, as convolution kernels are implicit matrix products.
NAME_PATTERNS = (("attention", ("flash", "fmha", "attention")),
                 ("convolution", ("fprop", "convolve", "cudnn")),
                 ("matrix", ("gemm", "cutlass", "xmma", "cublas", "nvjet")),
                 ("norm", ("layer_norm", "layernorm")),
                 ("elementwise", ("elementwise", "copy", "cat", "reduce", "index", "memcpy", "memset", "fill")))


def kernel_class(name):
    """Returns the class of a GPU kernel from its name."""
    name = name.lower()
    if name.startswith(TEMPLATE_PREFIX):
        return "matrix"
    if name.startswith(GENERATED_PREFIX):
        return "generated"
    return next((kind for kind, patterns in NAME_PATTERNS if any(pattern in name for pattern in patterns)), "other")


def count_operations(model, frames, query, device):
    """Counts the floating-point operations of one eager forward pass on `frames`: attention across frames and within
    a frame, and the matrix products of the linear layers.

    The image encoder's attention modules call their attention function directly, without an `attend` attribute, so
    their operations are counted from their input: self-attention over its tokens, heads x head size = its width.
    """
    operations = {"attention_across_frames": 0.0, "attention_within_frames": 0.0, "matrix": 0.0}
    across = set(model.cross_frame_attention_layers())

    def attention(module, q, k):
        kind = "attention_across_frames" if module in across else "attention_within_frames"
        query_rows = q.shape[:3].numel()            # sequences x heads x queries
        operations[kind] += PRODUCTS_PER_ATTENTION * FLOPS_PER_MULTIPLY_ADD * query_rows * k.shape[2] * q.shape[3]

    def encoder_attention(module, inputs, output):
        sequences, tokens, width = inputs[0].shape
        operations["attention_within_frames"] += (PRODUCTS_PER_ATTENTION * FLOPS_PER_MULTIPLY_ADD * sequences
                                                  * tokens * tokens * width)

    def linear(module, inputs, output):
        operations["matrix"] += FLOPS_PER_MULTIPLY_ADD * inputs[0].numel() * module.out_features

    modules = list(model.modules())
    handles = [m.register_forward_hook(linear) for m in modules if isinstance(m, nn.Linear)]
    handles += [m.register_forward_hook(encoder_attention) for m in modules if isinstance(m, FlashAttention)]
    try:
        with observed_attention([m for m in modules if hasattr(m, "attend")], attention):
            common.forward(model, frames, query, device)
    finally:
        for handle in handles:
            handle.remove()
    return operations


def kernel_times(function):
    """Runs `function` once under the PyTorch profiler; returns the GPU milliseconds and calls of every kernel name."""
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profiler:
        function()
        torch.cuda.synchronize()
    kernels = defaultdict(lambda: {"ms": 0.0, "calls": 0})
    for event in profiler.events():
        if event.device_type == torch.autograd.DeviceType.CUDA:
            kernels[event.name]["ms"] += event.device_time / US_PER_MS
            kernels[event.name]["calls"] += 1
    return kernels


def measure(model, frames, query, device, operations, args):
    """Times and profiles the network on `frames`; returns its kernel time per class and the achieved throughput."""
    def network():
        return common.forward(model, frames, query, device)

    for _ in range(args.warmup):
        network()
    wall_s = common.median_seconds(network, args.repeats)[0]
    kernels = kernel_times(network)
    class_ms = defaultdict(float)
    for name, kernel in kernels.items():
        class_ms[kernel_class(name)] += kernel["ms"]
    flops = {"attention": operations["attention_across_frames"] + operations["attention_within_frames"],
             "matrix": operations["matrix"]}
    achieved = {}
    for kind, count in flops.items():
        rate = count / (class_ms[kind] / MS_PER_S) if class_ms[kind] else float("nan")
        achieved[kind] = {"kernel_ms": class_ms[kind], "tflops": rate / TERA,
                          "peak_pct": 100 * rate / (args.peak_tflops * TERA)}
    top = sorted(kernels.items(), key=lambda item: -item[1]["ms"])[:args.top_kernels]
    return {"wall_ms": wall_s * MS_PER_S, "kernel_ms": sum(class_ms.values()),
            "class_ms": dict(sorted(class_ms.items(), key=lambda item: -item[1])), "achieved": achieved,
            "top_kernels": [{"name": name, "class": kernel_class(name), **kernel} for name, kernel in top]}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=common.HelpFormatter)
    parser.add_argument("--ckpt", default="ckpt",
                        help="folder holding model.safetensors + config.json, or a Hugging Face repo id")
    parser.add_argument("--profile", default="full", choices=common.PROFILES, help="profile holding the stream clip")
    parser.add_argument("--clip", default="spin", help="stream clip of the profile")
    parser.add_argument("--window", type=int, default=32, help="frames of the window")
    parser.add_argument("--methods", nargs="+", default=list(NETWORK_METHODS), choices=NETWORK_METHODS,
                        help="methods of methods.py whose network is measured")
    parser.add_argument("--peak-tflops", type=float, default=L40_BF16_DENSE_TFLOPS,
                        help="the GPU's dense bf16 tensor-core peak in TFLOP/s (the default is an NVIDIA L40's)")
    parser.add_argument("--warmup", type=int, default=3,
                        help="untimed calls first (with max-autotune the second call of a shape still compiles)")
    parser.add_argument("--repeats", type=int, default=5, help="timed calls")
    parser.add_argument("--top-kernels", type=int, default=15, help="kernels with the most GPU time kept in the result")
    parser.add_argument("--out", type=Path, default=Path("results/throughput"), help="output folder")
    args = parser.parse_args()
    device = torch.device("cuda")
    config = common.load_config(args.profile)
    settings = config["settings"]
    entry = common.stream_entry(config, args.clip)
    frames = common.stream_frames(entry, settings)[0][:args.window]
    if frames.shape[0] < args.window:
        raise SystemExit(f"the clip has {frames.shape[0]} frames, fewer than the window {args.window}")
    frames = frames.to(device)              # the copy of the frames to the GPU is not part of the network
    query = args.window - 1
    environment = common.environment(common.process_ids())
    if environment.get("other_gpu_processes"):
        print(f"WARNING: other processes on the GPU, timings are not valid: {environment['other_gpu_processes']}")

    model = common.load_model(args.ckpt, device)
    operations = count_operations(model, frames, query, device)
    H, W = frames.shape[1:3]
    tokens_per_frame = common.tokens_per_frame(model, H, W)
    del model
    torch.cuda.empty_cache()
    attention = operations["attention_across_frames"] + operations["attention_within_frames"]
    print(f"{args.clip}: window {args.window} frames {W}x{H}, {tokens_per_frame} tokens per frame | operations: "
          f"attention {attention / TERA:.2f} TFLOP ({operations['attention_across_frames'] / TERA:.2f} across "
          f"frames), matrix products {operations['matrix'] / TERA:.2f} TFLOP")
    print(f"{environment['gpu']}: dense bf16 peak {args.peak_tflops:g} TFLOP/s", flush=True)

    result = {"profile": args.profile, "clip": args.clip, "window": args.window, "size": [H, W],
              "tokens_per_frame": tokens_per_frame, "peak_tflops": args.peak_tflops, "operations": operations,
              "methods": {}, "environment": environment}
    for name in args.methods:
        model = METHODS[name](args.ckpt, settings).model
        row = measure(model, frames, query, device, operations, args)
        result["methods"][name] = row
        print(f"{name}: wall {row['wall_ms']:.0f} ms, GPU kernels {row['kernel_ms']:.0f} ms")
        for kind, ms in row["class_ms"].items():
            line = f"  {kind:<12} {ms:8.1f} ms {100 * ms / row['kernel_ms']:5.1f}%"
            if kind in row["achieved"]:
                achieved = row["achieved"][kind]
                line += f" | {achieved['tflops']:.0f} TFLOP/s, {achieved['peak_pct']:.0f}% of peak"
            print(line, flush=True)
        del model
        torch.cuda.empty_cache()
    common.write_json(args.out / "result.json", result)
    print(f"wrote {args.out / 'result.json'}")


if __name__ == "__main__":
    main()
