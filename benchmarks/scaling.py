"""Stream frame rate of ours (methods.py) for one window length, on the GPUs it is launched with.

A window of --window frames slides over the video one frame at a time, the newest frame being the query, and every
window is recomputed exactly, as inference_parallel.py --stream --compile does. The first window is processed once,
then --steps new frames are pushed one by one and rank 0 times every push; the first common.UNTIMED_PUSHES (2) may still
compile and are left out of the frame rate.

    torchrun --standalone --nproc_per_node 1 benchmarks/scaling.py --ckpt ckpt --window 32
    torchrun --standalone --nproc_per_node 2 benchmarks/scaling.py --ckpt ckpt --window 32

Writes OUT/w<window>-g<GPUs>.json; figures.py divides the one-GPU time per frame by the time on more GPUs.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

import common
from methods import make_method


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=common.HelpFormatter)
    parser.add_argument("--ckpt", default="ckpt",
                        help="folder holding model.safetensors + config.json, or a Hugging Face repo id")
    parser.add_argument("--video", default="examples/spin.mp4",
                        help="video, relative to the repository root or absolute")
    parser.add_argument("--window", type=int, default=32, help="frames of the window")
    parser.add_argument("--steps", type=int, default=18,
                        help="new frames pushed after the first window (the first 2 untimed, 16 timed as the suite)")
    parser.add_argument("--start-frame", type=int, default=0, help="first frame read from the video")
    parser.add_argument("--frame-interval", type=int, default=0,
                        help="stride between the frames read; 0 spreads them over the video, as inference.py")
    parser.add_argument("--out", type=Path, default=Path("results/scaling"), help="output folder")
    args = parser.parse_args()
    if args.steps <= common.UNTIMED_PUSHES:
        raise SystemExit(f"--steps must exceed the {common.UNTIMED_PUSHES} pushes left out of the frame rate")
    report = common.join_process_group()
    gpus = common.world_size()
    settings = common.load_settings()
    frames, _ = common.load_frames(args.video, settings, args.window + args.steps, args.start_frame,
                                   args.frame_interval)
    if frames.shape[0] < args.window + args.steps:
        raise SystemExit(f"{args.video} gives {frames.shape[0]} frames, fewer than window + steps")
    method = make_method("ours", args.ckpt, settings)
    torch.cuda.reset_peak_memory_stats()
    method.stream_start(frames[:args.window])
    push_s = [common.timed_call(lambda: method.stream_step(frame))[1] for frame in frames[args.window:]]
    steady = push_s[common.UNTIMED_PUSHES:]
    result = {"video": args.video, "window": args.window, "gpus": gpus, "steps": args.steps,
              "size": list(frames.shape[1:3]), "push_s": push_s, "compiling_pushes": common.UNTIMED_PUSHES,
              "median_s_per_frame": float(np.median(steady)), "frames_per_s": 1 / float(np.mean(steady)),
              "peak_gpu_memory_gb": torch.cuda.max_memory_allocated() / common.GB}
    dist.destroy_process_group()
    if not report:
        return
    path = args.out / f"w{args.window}-g{gpus}.json"
    common.write_json(path, result)
    print(f"stream: {args.steps} frames, window {args.window}, {gpus} GPU(s): {result['frames_per_s']:.2f} frames/s "
          f"(median {result['median_s_per_frame']:.3f} s per frame) | wrote {path}")


if __name__ == "__main__":
    main()
