"""The four methods the benchmark compares, by name (`METHODS`), each adding one step to the one before:

    released      inference.py: the network under bf16 autocast, then the released per-pixel SE(3) fit
                  (mose3.utils.per_point_se3)
    compiled      the image encoder's blocks, pi3's decoder layers and the tracking blocks compiled with torch.compile
                  (max-autotune), then the released fit
    compiled_fit  the compiled network and the attention fit (mose3.parallel.se3) on one GPU
    ours          mose3.parallel on the GPUs it is launched with (one process per GPU under torchrun, also for
                  one GPU): bf16 weights and fused MLP kernels, the model compiled with max-autotune, the frames
                  split across the GPUs, outputs copied to host memory while the SE(3) fit still runs, and in a
                  stream each frame's encoder tokens kept while the frame stays in the window

Inputs are uint8 frames [T, H, W, 3] in CPU memory, as a video decoder delivers them; outputs are the CPU tensors of
`common.OUTPUT_KEYS` at full resolution. Offline, `process_clip(frames, query_idx)` runs a whole clip. A stream calls
`stream_start` with its first `window` frames once, then `stream_step` with every new frame; each returns the
outputs for the last `window` frames, the newest frame being the query, and every window is recomputed exactly.
Under torchrun every process makes the same calls, and the processes other than rank 0 get None.
"""

import torch
import torch._dynamo
import torch.distributed as dist

import common
from mose3.parallel import SplitStream, compile_model, use_fast_kernels
from mose3.utils.per_point_se3 import fit_per_pixel_se3

# torch.compile keeps one graph per input shape (dynamic=False), and the suite has more clip shapes than its default
# limit, past which it would fall back to the uncompiled code.
COMPILED_SHAPES = 64
# Every compiled method uses the same mode, so that a comparison between them is not a comparison of compile modes.
COMPILE_MODE = "max-autotune-no-cudagraphs"
# Modes `ours` can be built with: COMPILE_MODE for every result of the suite; inductor's default compiles in minutes
# instead of tens of minutes (for a short run on other GPUs); none leaves the model uncompiled.
COMPILE_MODES = (COMPILE_MODE, "default", "none")


class OneGPUMethod:
    """A method on one GPU; a stream step recomputes the whole window."""

    multi_gpu = False

    def __init__(self, ckpt, settings):
        self.settings = settings
        self.device = torch.device("cuda")
        self.model = common.load_model(ckpt, self.device)

    def process_clip(self, frames_u8, query_idx):
        raise NotImplementedError

    def stream_start(self, frames_u8):
        self.window = frames_u8.clone()
        return self.process_clip(self.window, self.window.shape[0] - 1)

    def stream_step(self, frame_u8):
        self.window = torch.cat([self.window[1:], frame_u8[None]])
        return self.process_clip(self.window, self.window.shape[0] - 1)


class Released(OneGPUMethod):
    """inference.py's computation from frames in memory to outputs in memory, without decoding or writing files."""

    @torch.no_grad()
    def process_clip(self, frames_u8, query_idx):
        out, tracks, _ = common.forward(self.model, frames_u8, query_idx, self.device)
        se3 = fit_per_pixel_se3(tracks=tracks, rigidity_emb=out["rigidity_emb"][0].float(), query_idx=query_idx,
                                num_ref_pts=self.settings["num_ref_pts"], temperature=self.settings["se3_temp"],
                                sigma_px=self.settings["se3_sigma_px"], device=self.device)
        return {"tracks": tracks.cpu(), "visibility": out["visibility_logits"][0].float().cpu(),
                "se3_quat": se3["quat"], "se3_trans": se3["trans"], "se3_ok": se3["ok"]}


class Compiled(OneGPUMethod):
    """The released computation with the encoder, decoder and tracking blocks compiled (weights unchanged); tracks
    and visibility are copied to pinned host memory while the SE(3) fit runs."""

    def __init__(self, ckpt, settings):
        super().__init__(ckpt, settings)
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, COMPILED_SHAPES)
        base = self.model.base
        for block in list(getattr(base.encoder, "blocks", [])) + list(base.decoder) + list(self.model.tracking_blocks):
            block.forward = torch.compile(block.forward, dynamic=False, mode=COMPILE_MODE)

    @torch.no_grad()
    def process_clip(self, frames_u8, query_idx):
        out, tracks, _ = common.forward(self.model, frames_u8, query_idx, self.device)
        host = common.to_pinned({"tracks": tracks, "visibility": out["visibility_logits"][0].float()})
        se3 = self.fit(tracks, out["rigidity_emb"][0].float(), query_idx)
        return {**host, "se3_quat": se3["quat"], "se3_trans": se3["trans"], "se3_ok": se3["ok"]}

    def fit(self, tracks, rigidity_emb, query_idx):
        """Runs the released fit, whose outputs reach host memory after every copy queued before it."""
        return fit_per_pixel_se3(tracks, rigidity_emb, query_idx=query_idx, num_ref_pts=self.settings["num_ref_pts"],
                                 temperature=self.settings["se3_temp"], sigma_px=self.settings["se3_sigma_px"])


class CompiledFit(Compiled):
    """The compiled network with the attention fit on one GPU."""

    def __init__(self, ckpt, settings):
        if settings["se3_sigma_px"]:
            raise ValueError("the attention fit has no pixel-distance weight: se3_sigma_px must be 0")
        super().__init__(ckpt, settings)

    def fit(self, tracks, rigidity_emb, query_idx):
        se3 = common.to_pinned(common.attention_fit(tracks, rigidity_emb, query_idx, self.settings["num_ref_pts"],
                                                  self.settings["se3_temp"]))
        torch.cuda.current_stream().synchronize()
        return se3


class Ours:
    """mose3.parallel, as inference_parallel.py --compile runs it; offline clips go through the same engine as
    streams (a clip is one `start`)."""

    multi_gpu = True

    def __init__(self, ckpt, settings, compile_mode=COMPILE_MODE):
        if not dist.is_initialized():
            raise SystemExit("ours runs under torchrun, also on one GPU: torchrun --standalone --nproc_per_node 1 ...")
        if settings["se3_sigma_px"]:
            raise ValueError("the attention fit has no pixel-distance weight: se3_sigma_px must be 0")
        model = use_fast_kernels(common.load_model(ckpt, torch.device("cuda", torch.cuda.current_device())))
        if compile_mode != "none":
            compile_model(model, mode=compile_mode)
        self.engine = SplitStream(model, host_outputs=True, num_reference_points=settings["num_ref_pts"],
                                  temperature=settings["se3_temp"])

    def process_clip(self, frames_u8, query_idx):
        return self.engine.start(frames_u8, query_idx)

    def stream_start(self, frames_u8):
        return self.engine.start(frames_u8)

    def stream_step(self, frame_u8):
        return self.engine.push(frame_u8)


METHODS = {"released": Released, "compiled": Compiled, "compiled_fit": CompiledFit, "ours": Ours}


def make_method(name, ckpt, settings, **options):
    """Builds method `name` (with `options` for its class, such as `compile_mode` for ours), checking that it can run
    on the GPUs it was launched with."""
    method_class = METHODS[name]
    if common.world_size() > 1 and not method_class.multi_gpu:
        raise SystemExit(f"{name} runs on one GPU: launch it without torchrun, or with --nproc_per_node 1")
    return method_class(ckpt, settings, **options)
