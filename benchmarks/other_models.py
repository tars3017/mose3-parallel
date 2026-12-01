"""Splits two other models of the family, pi3 and VGGT, across GPUs with MoSE3's multi-GPU runtime, and times them
against one GPU.

`mose3.parallel` divides the frames of a clip among the GPUs and makes every layer that attends across frames attend
over the frames of all GPUs (`frames_split_across_gpus`, ring attention); the rest of the model runs unchanged on each
GPU's frames. Any model whose cross-frame attention modules call a replaceable `attend` can be split this way:

    pi3     the geometry model MoSE3 runs alongside, from MoSE3's weights (which keep it frozen), with the fast
            kernels of `mose3.parallel` (`use_fast_kernels`). The odd layers of its decoder attend across frames.
    vggt    VGGT-1B (facebookresearch/vggt) without its tracking head. Its global blocks and its camera head attend
            across frames; their attention modules are wrapped here to call `attend`. VGGT gives the clip's first
            frame camera and register tokens of its own, so a GPU without that frame gives all its frames the
            tokens of the other frames.

For each frame count, consecutive frames of one video run on GPU 0 alone and split evenly over all GPUs of the
launch, taking turns for --rounds rounds (the order flips every round) with the same compiled transformer blocks.
Both runs are timed in one launch so that drift between launches (clocks, temperature) stays out of their ratio and
both outputs are at hand for the parity check. A run lasts until the slowest GPU is done and every output is on GPU 0;
the speedup is the ratio of the median times. Parity: the largest difference of each output between the split and
the one-GPU run, and the relative difference of the 3D points, next to the same for the one-GPU run on reordered
frames, which differs from the one-GPU run only by floating-point rounding.

    torchrun --standalone --nproc_per_node 2 benchmarks/other_models.py --model pi3 --ckpt ckpt
    torchrun --standalone --nproc_per_node 2 benchmarks/other_models.py --model vggt

Writes OUT/<model>-g<GPUs>.json. VGGT is not a dependency of this repository; install its code with
`pip install --no-deps git+https://github.com/facebookresearch/vggt` and `pip install einops` (--no-deps keeps this
environment's PyTorch and NumPy). Its weights (facebook/VGGT-1B, downloaded on first use) are under CC BY-NC 4.0.
"""

import argparse
import contextlib
from pathlib import Path

import numpy as np
import torch
import torch._dynamo
import torch._inductor.config
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

import common
from mose3.parallel import FrameSplit, use_fast_kernels
from mose3.parallel.frames import frames_split_across_gpus, receive_on_first_gpu, send_to_first_gpu

WARM_CALLS = 3              # untimed calls of each run per frame count; with max-autotune the second may still compile
RECOMPILE_LIMIT = 64        # compiled graphs kept per block: one per input shape and attention (one GPU or split)
VGGT_WIDTH = 518            # VGGT's input width; the height follows the video's aspect ratio
PERCENTILES = (50, 99)      # of the relative difference of the 3D points
MS_PER_S = 1e3
VGGT_INSTALL = "pip install --no-deps git+https://github.com/facebookresearch/vggt && pip install einops"
# VGGT's tokens with one slot for the clip's first frame (slot 0) and one for every other frame (slot 1).
FIRST_FRAME_TOKENS = ("camera_token", "register_token")


class CrossFrameLayers:
    """What `frames_split_across_gpus` needs of a model: its attention modules that attend across frames, each calling
    `self.attend(q, k, v, half_dtypes=...)`."""

    # Set during a split, as on MoSE3; pi3 and VGGT have no sums over frames, so nothing reads it.
    sum_over_frames = None

    def __init__(self, layers):
        self.layers = list(layers)

    def cross_frame_attention_layers(self):
        return self.layers


def _vggt_sdpa(q, k, v, half_dtypes):
    """VGGT's own attention call (vggt.layers.attention.Attention in evaluation mode)."""
    return F.scaled_dot_product_attention(q, k, v)


class VGGTAttention(nn.Module):
    """VGGT's attention module with the attention itself as a replaceable `attend`, as in mose3's FlashAttentionRope.

    It computes q, k and v as VGGT does. Under autocast, VGGT's q and k leave their LayerNorm in float32 and v leaves
    its linear layer in autocast's dtype; VGGT leaves the cast to autocast, which casts the inputs of
    scaled_dot_product_attention. That cast is made here, before `attend`, so that the attention over all GPUs gets
    inputs of one dtype as well.
    """

    attend = staticmethod(_vggt_sdpa)

    def __init__(self, attention):
        super().__init__()
        self.attention = attention

    def forward(self, x, pos=None):
        attention = self.attention
        B, N, C = x.shape
        qkv = attention.qkv(x).reshape(B, N, 3, attention.num_heads, attention.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = attention.q_norm(q), attention.k_norm(k)
        if attention.rope is not None:
            q, k = attention.rope(q, pos), attention.rope(k, pos)
        q, k = q.to(v.dtype), k.to(v.dtype)
        x = self.attend(q, k, v, half_dtypes=(torch.float16, torch.bfloat16))
        x = x.transpose(1, 2).reshape(B, N, C)
        return attention.proj_drop(attention.proj(x))


class Runner:
    """A model of the family, run on one GPU or with its frames split across GPUs.

    A subclass sets `model`, `cross_frame` (its CrossFrameLayers), `weights`, `patch_size` and
    `tokens_before_patches` in its constructor, and `outputs` (the per-frame outputs gathered and compared),
    `points_output` (the one holding 3D points) and `compile_mode` (its default) on the class; it defines `images`
    and `blocks`.
    """

    def __call__(self, images):
        """Runs the model under bf16 autocast on images [frames, 3, H, W] in [0, 1]; returns its per-frame outputs
        [frames, ...] in float32."""
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.model(images[None])
        return {key: out[key][0].float().contiguous() for key in self.outputs}

    def split_across_gpus(self, split):
        """Makes the model's attention across frames include the frames held by the other GPUs of `split`."""
        return frames_split_across_gpus(self.cross_frame, split)

    def tokens_per_frame(self, height, width):
        return self.tokens_before_patches + (height // self.patch_size) * (width // self.patch_size)


class Pi3Runner(Runner):
    """pi3 from MoSE3's weights with the fast kernels of `mose3.parallel`. Its decoder alternates attention within a
    frame and across frames; the odd layers attend across frames."""

    outputs = ("local_points", "conf", "camera_poses")
    points_output = "local_points"
    compile_mode = "max-autotune-no-cudagraphs"

    def __init__(self, args, device):
        self.weights = args.ckpt
        self.model = use_fast_kernels(common.load_model(args.ckpt, device)).base
        self.cross_frame = CrossFrameLayers(block.attn for index, block in enumerate(self.model.decoder)
                                            if index % 2 == 1)
        self.patch_size, self.tokens_before_patches = self.model.patch_size, self.model.patch_start_idx

    def images(self, frames_u8, device):
        return frames_u8.to(device).permute(0, 3, 1, 2).float() / 255.0

    def blocks(self):
        heads = (self.model.point_decoder, self.model.conf_decoder, self.model.camera_decoder)
        return (list(self.model.encoder.blocks) + list(self.model.decoder)
                + [block for head in heads for block in head.blocks])


class VGGTRunner(Runner):
    """VGGT without its tracking head. Its aggregator alternates attention within a frame (frame blocks) and across
    frames (global blocks); its camera head attends across the frames' camera tokens."""

    outputs = ("pose_enc", "depth", "depth_conf", "world_points", "world_points_conf")
    points_output = "world_points"
    compile_mode = "default"

    def __init__(self, args, device):
        try:
            from vggt.models.vggt import VGGT
        except ImportError as error:
            raise SystemExit(f"--model vggt needs VGGT ({error}): {VGGT_INSTALL}") from error
        self.weights = args.vggt_weights
        self.model = VGGT.from_pretrained(args.vggt_weights, enable_track=False).to(device).eval()
        aggregator = self.model.aggregator
        cross_frame_blocks = list(aggregator.global_blocks) + list(self.model.camera_head.trunk)
        for block in cross_frame_blocks:
            block.attn = VGGTAttention(block.attn)
        self.cross_frame = CrossFrameLayers(block.attn for block in cross_frame_blocks)
        self.patch_size, self.tokens_before_patches = aggregator.patch_size, aggregator.patch_start_idx
        # The same tokens with the other frames' slot in both slots, for a GPU without the clip's first frame.
        self.tokens_without_first_frame = {
            name: nn.Parameter(getattr(aggregator, name)[:, [1, 1]], requires_grad=False)
            for name in FIRST_FRAME_TOKENS}

    def images(self, frames_u8, device):
        """Resizes frames to VGGT's input width, the height scaled alike and rounded to whole patches."""
        images = frames_u8.to(device).permute(0, 3, 1, 2).float() / 255.0
        H, W = images.shape[-2:]
        height = round(H * VGGT_WIDTH / W / self.patch_size) * self.patch_size
        images = F.interpolate(images, size=(height, VGGT_WIDTH), mode="bilinear", align_corners=False, antialias=True)
        return images.clamp(0, 1)

    def blocks(self):
        aggregator = self.model.aggregator
        return list(aggregator.patch_embed.blocks) + list(aggregator.frame_blocks) + list(aggregator.global_blocks)

    @contextlib.contextmanager
    def split_across_gpus(self, split):
        """As `Runner.split_across_gpus`; a GPU without the clip's first frame also gives all its frames the other
        frames' camera and register tokens."""
        aggregator = self.model.aggregator
        originals = {name: getattr(aggregator, name) for name in FIRST_FRAME_TOKENS}
        if split.frames.start > 0:
            for name, tokens in self.tokens_without_first_frame.items():
                setattr(aggregator, name, tokens)
        try:
            with super().split_across_gpus(split):
                yield
        finally:
            for name, tokens in originals.items():
                setattr(aggregator, name, tokens)


RUNNERS = {"pi3": Pi3Runner, "vggt": VGGTRunner}


def compile_blocks(blocks, mode):
    """Compiles each transformer block on its own with torch.compile."""
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, RECOMPILE_LIMIT)
    # As in mose3.parallel.compile_model: compiled graphs keep the exchanges between GPUs in program order.
    torch._inductor.config.reorder_for_peak_memory = False
    for block in blocks:
        block.forward = torch.compile(block.forward, dynamic=False, mode=mode)


def gather_frames(outputs, split):
    """Collects every GPU's per-frame outputs on group rank 0, in frame order; returns None on the other GPUs."""
    tensors = list(outputs.values())
    if split.rank != 0:
        for request in send_to_first_gpu(tensors, split):
            request.wait()
        return None
    requests, received = receive_on_first_gpu(tensors, split, split.frame_counts, 0)
    for request in requests:
        request.wait()
    return {key: torch.cat([value] + [parts[index] for parts in received])
            for index, (key, value) in enumerate(outputs.items())}


def run_split(runner, images, split):
    """Runs `runner` on this GPU's share of `images` with the frames split across GPUs; returns the outputs of every
    frame on group rank 0, None on the other GPUs."""
    with runner.split_across_gpus(split):
        outputs = runner(images[split.frames.start:split.frames.stop])
    return gather_frames(outputs, split)


def run_reordered(runner, images):
    """Runs `runner` on one GPU on the frames in another order and puts the outputs back in clip order. Frame 0 stays
    first, since VGGT gives the first frame tokens of its own."""
    order = torch.tensor([0] + list(range(images.shape[0] - 1, 0, -1)), device=images.device)
    outputs = runner(images[order])
    back = torch.argsort(order)
    return {key: value[back] for key, value in outputs.items()}


def differences(reference, other, points_output):
    """How far `other`'s outputs are from `reference`'s: the largest absolute difference of each output, and the
    distance between the 3D points as a share of the reference point's distance from the origin."""
    largest = {key: (other[key] - reference[key]).abs().max().item() for key in reference}
    points = reference[points_output]
    relative = (other[points_output] - points).norm(dim=-1) / points.norm(dim=-1).clamp(min=common.DIVISION_GUARD)
    relative = relative.flatten().cpu().numpy()
    points_diff = {f"p{q}": float(np.percentile(relative, q)) for q in PERCENTILES}
    points_diff["max"] = float(relative.max())
    return {"max_abs_diff": largest, "points_rel_diff": points_diff}


def time_in_turns(runs, rounds):
    """Seconds of each run over `rounds` rounds of one call each, the order reversed every other round."""
    names = list(runs)
    seconds = {name: [] for name in names}
    for round_index in range(rounds):
        for name in names if round_index % 2 == 0 else names[::-1]:
            seconds[name].append(common.slowest_seconds(runs[name]))
    return seconds


def measure(runner, images, rounds, report):
    """Times `runner` on `images` on GPU 0 alone and split over every GPU, taking turns, and compares their outputs.
    Returns the record of this frame count on the reporting GPU, None on the others."""
    split = FrameSplit.even(images.shape[0])
    runs = {"one_gpu": lambda: runner(images) if report else None,
            "split": lambda: run_split(runner, images, split)}
    for _ in range(WARM_CALLS):
        outputs = {name: run() for name, run in runs.items()}
    seconds = time_in_turns(runs, rounds)
    record = None
    if report:
        one_gpu, split_median = float(np.median(seconds["one_gpu"])), float(np.median(seconds["split"]))
        record = {"frames": images.shape[0], "frames_per_gpu": split.frame_counts, "one_gpu_s": seconds["one_gpu"],
                  "split_s": seconds["split"], "one_gpu_median_s": one_gpu, "split_median_s": split_median,
                  "speedup": one_gpu / split_median,
                  "split_vs_one_gpu": differences(outputs["one_gpu"], outputs["split"], runner.points_output),
                  "reordered_vs_one_gpu": differences(outputs["one_gpu"], run_reordered(runner, images),
                                                      runner.points_output)}
    dist.barrier()
    return record


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=common.HelpFormatter)
    parser.add_argument("--model", required=True, choices=list(RUNNERS), help="model split across the GPUs")
    parser.add_argument("--ckpt", default="ckpt",
                        help="pi3: MoSE3 weights, whose frozen pi3 is timed (folder holding model.safetensors + "
                             "config.json, or a Hugging Face repo id)")
    parser.add_argument("--vggt-weights", default="facebook/VGGT-1B",
                        help="vggt: VGGT weights (Hugging Face repo id or folder)")
    parser.add_argument("--video", default="examples/spin.mp4",
                        help="video, relative to the repository root or absolute")
    parser.add_argument("--start-frame", type=int, default=0, help="first frame read from the video")
    parser.add_argument("--frame-interval", type=int, default=1, help="stride between the frames read (1: consecutive)")
    parser.add_argument("--frames", type=int, nargs="+", default=[8, 16, 32],
                        help="frame counts, each timed on its own")
    parser.add_argument("--rounds", type=int, default=12,
                        help="timed rounds per frame count, one call of each run per round")
    parser.add_argument("--compile-mode", default=None,
                        help="torch.compile mode of the transformer blocks, or 'none' to leave them uncompiled; when "
                             "not given, max-autotune-no-cudagraphs for pi3 (as mose3.parallel compiles MoSE3) and "
                             "inductor's default for vggt (faster to compile)")
    parser.add_argument("--out", type=Path, default=Path("results/other_models"), help="output folder")
    args = parser.parse_args()
    report = common.join_process_group()
    gpus = common.world_size()
    if gpus < 2:
        raise SystemExit("splitting needs at least two GPUs: torchrun --standalone --nproc_per_node 2 ...")
    device = torch.device("cuda", torch.cuda.current_device())
    frames_u8, _ = common.load_frames(args.video, common.load_settings(), max(args.frames), args.start_frame,
                                      args.frame_interval)
    if frames_u8.shape[0] < max(args.frames):
        raise SystemExit(f"{args.video} gives {frames_u8.shape[0]} frames, fewer than {max(args.frames)}")

    runner = RUNNERS[args.model](args, device)
    compile_mode = args.compile_mode or runner.compile_mode
    if compile_mode != "none":
        compile_blocks(runner.blocks(), compile_mode)
    images = runner.images(frames_u8, device)
    height, width = images.shape[-2:]
    tokens_per_frame = runner.tokens_per_frame(height, width)
    if report:
        print(f"{args.model} at {height} x {width} ({tokens_per_frame} tokens per frame), {gpus} GPUs", flush=True)

    records = []
    for count in args.frames:
        record = measure(runner, images[:count], args.rounds, report)
        if report:
            records.append(record)
            split_diff = record["split_vs_one_gpu"]["points_rel_diff"]["p99"]
            reordered_diff = record["reordered_vs_one_gpu"]["points_rel_diff"]["p99"]
            print(f"  {count} frames: one GPU {MS_PER_S * record['one_gpu_median_s']:.1f} ms, {gpus} GPUs "
                  f"{MS_PER_S * record['split_median_s']:.1f} ms, {record['speedup']:.2f}x | {runner.points_output} "
                  f"rel. diff p99: split {split_diff:.1e}, frames reordered {reordered_diff:.1e}", flush=True)
    process_ids = common.process_ids()
    environment = common.environment(process_ids) if report else None
    dist.destroy_process_group()
    if not report:
        return
    result = {"model": args.model, "weights": runner.weights, "video": args.video, "start_frame": args.start_frame,
              "frame_interval": args.frame_interval, "gpus": gpus, "image_size": [height, width],
              "tokens_per_frame": tokens_per_frame, "compile_mode": compile_mode, "warm_calls": WARM_CALLS,
              "rounds": args.rounds, "points_output": runner.points_output, "frame_counts": records,
              "environment": environment}
    path = args.out / f"{args.model}-g{gpus}.json"
    common.write_json(path, result)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
