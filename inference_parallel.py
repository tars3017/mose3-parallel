"""Run MoSE3 with the frames of a video split across GPUs (one process per GPU, launched with torchrun). The
predictions equal those of inference.py up to floating-point rounding.

A clip, its frames divided among the GPUs; writes ``predictions.npz`` as inference.py does:

    torchrun --standalone --nproc_per_node 2 inference_parallel.py --ckpt ckpt --video examples/spin.mp4

A stream: a window of ``--window`` frames slides over the clip one frame at a time, the newest frame being the
query, and every window is recomputed exactly. Prints the frame rate and writes the last window's predictions:

    torchrun --standalone --nproc_per_node 2 inference_parallel.py --ckpt ckpt --video examples/spin.mp4 \\
        --stream --window 32 --compile

``--compile`` compiles the model with torch.compile (max-autotune): the first windows then take minutes, so it pays
off for streams rather than single clips. The SE(3) fit's pixel-distance weight (inference.py --se3_dist_weight) is
not supported.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from inference import DEFAULTS, resolve_clip_config, save_clip_outputs
from mose3.models.mose3 import MoSE3
from mose3.parallel import SplitStream, compile_model, init_distributed, use_fast_kernels
from mose3.utils.video_io import load_image_dir_clip, load_video_clip

UNTIMED_PUSHES = 2      # with --compile, the first new frames can still compile; the frame rate leaves them out


def load_frames(cfg):
    """The sampled frames [T, H, W, 3] uint8 of a resolved clip config (records their source indices in it)."""
    loader, source = ((load_image_dir_clip, cfg["image_dir"]) if cfg.get("image_dir") is not None
                      else (load_video_clip, cfg["video_path"]))
    frames_u8, frame_indices, _ = loader(source, num_frames=cfg["num_frames"], start_frame=cfg["start_frame"],
                                         frame_interval=cfg["frame_interval"], max_w=cfg["max_w"],
                                         max_h=cfg["max_h"], central_crop=bool(cfg["central_crop"]))
    cfg["frame_indices"] = [int(i) for i in frame_indices]
    return frames_u8


def run_clip(engine, frames_u8, query_idx):
    """Runs one clip split across the GPUs; returns inference.py's predictions on rank 0 and None elsewhere."""
    outputs = engine.start(torch.from_numpy(frames_u8), query_idx)
    if outputs is None:
        return None
    T, H, W, _ = frames_u8.shape
    fx, fy = outputs["track_focal"].tolist()
    return {
        "images": frames_u8,
        "tracks": outputs["tracks"].numpy(),
        "visibility": outputs["visibility"].numpy(),
        "rigidity_emb": outputs["rigidity_emb"].numpy(),
        "se3_quat": outputs["se3_quat"].numpy(),
        "se3_trans": outputs["se3_trans"].numpy(),
        "se3_valid": outputs["se3_ok"].numpy(),
        "camera_poses": outputs["camera_poses"].numpy(),
        "intrinsics": np.array([[fx, 0, 0.5 * W - 0.5], [0, fy, 0.5 * H - 0.5], [0, 0, 1]], np.float32),
        "query_idx": np.int64(query_idx),
    }


def run_stream(model, frames_u8, window, fit):
    """Slides a window over the clip and prints the time per frame (rank 0)."""
    stream = SplitStream(model, host_outputs=True, **fit)
    stream.start(torch.from_numpy(frames_u8[:window]))
    seconds = []
    for index in range(window, frames_u8.shape[0]):
        torch.cuda.synchronize()
        start = time.perf_counter()
        stream.push(torch.from_numpy(frames_u8[index]))
        seconds.append(time.perf_counter() - start)
    if dist.get_rank() == 0 and seconds:
        steady = seconds[UNTIMED_PUSHES:] or seconds
        print(f"  stream: {len(seconds)} frames, window {window}: {1 / np.mean(steady):.2f} frames/s "
              f"(median {np.median(steady):.3f} s per frame)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True,
                   help="Folder holding model.safetensors + config.json, or a Hugging Face repo id.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", dest="video_path", help="Input video.")
    src.add_argument("--image_dir", help="Folder of frames, ordered by the numbers in their file names.")
    p.add_argument("--output_dir", help="Default: outputs/<video or folder name>.")
    p.add_argument("--num_frames", type=int, help=f"Default {DEFAULTS['num_frames']}.")
    p.add_argument("--start_frame", type=int)
    p.add_argument("--frame_interval", type=int,
                   help="Frame stride; 0 (default) spreads num_frames uniformly over the clip.")
    p.add_argument("--query_idx", type=int, help="Query frame among the sampled frames (default 0; with --stream, "
                                                 "the newest frame of each window).")
    p.add_argument("--max_w", type=int, help=f"Default {DEFAULTS['max_w']}.")
    p.add_argument("--max_h", type=int, help=f"Default {DEFAULTS['max_h']}.")
    p.add_argument("--central_crop", action="store_true", default=None,
                   help="Crop frames to a centered square before resizing.")
    p.add_argument("--num_ref_pts", type=int, help="SE(3) fit: query-frame pixels sampled as the reference pool "
                                                   f"(default {DEFAULTS['num_ref_pts']}).")
    p.add_argument("--stream", action="store_true", help="Slide a window over the clip, the newest frame as query.")
    p.add_argument("--window", type=int, default=32, help="Frames per window with --stream (default 32).")
    p.add_argument("--compile", action="store_true", help="torch.compile the model (max-autotune; slow first runs).")
    args = p.parse_args()

    device = init_distributed()
    rank = dist.get_rank()
    cfg = resolve_clip_config({k: getattr(args, k) for k in (
        "video_path", "image_dir", "output_dir", "num_frames", "start_frame", "frame_interval", "query_idx", "max_w",
        "max_h", "central_crop", "num_ref_pts")})
    frames_u8 = load_frames(cfg)
    if args.stream and args.window > frames_u8.shape[0]:
        raise ValueError(f"--window {args.window} is longer than the {frames_u8.shape[0]} sampled frames")

    if rank == 0:
        print(f"[load] ckpt={args.ckpt} on {dist.get_world_size()} GPUs")
    model = use_fast_kernels(MoSE3.from_pretrained(args.ckpt, strict=True).to(device).eval())
    if args.compile:
        compile_model(model)

    fit = dict(num_reference_points=int(cfg["num_ref_pts"]), temperature=float(cfg["se3_temp"]))
    if args.stream:
        run_stream(model, frames_u8, args.window, fit)
        frames_u8 = frames_u8[-args.window:]                 # the predictions of the last window
        cfg["frame_indices"] = cfg["frame_indices"][-args.window:]
        cfg["num_frames"] = args.window
        cfg["query_idx"] = args.window - 1
    clip = SplitStream(model, host_outputs=True, rigidity_of_all_frames=True, **fit)
    payload = run_clip(clip, frames_u8, int(cfg["query_idx"]))
    if rank == 0:
        save_clip_outputs(Path(cfg["output_dir"]), cfg, payload)
        print(f"  wrote {Path(cfg['output_dir']) / 'predictions.npz'}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
