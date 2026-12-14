"""Offline time against clip length: one method (methods.py) on clips of N consecutive frames of one video, the
first frame being the query.

Per length: --warmup untimed calls (a compiled method compiles for every new shape; with max-autotune it still
compiles in the second call, so give it 3), then --repeats timed calls; rank 0 records the median, the frame rate and
the peak GPU memory. A length that runs out of GPU memory is recorded as such and ends the sweep, and the script then
exits with status 1. Launched like run.py: `ours` under torchrun.

On several GPUs an out-of-memory error on one GPU can leave the others waiting in an exchange, so when a length may
not fit, run one length per process under `timeout` and stop at the first that fails:

    python benchmarks/length.py --ckpt ckpt --method released --lengths 32 64 128
    timeout 1h torchrun --standalone --nproc_per_node 2 benchmarks/length.py --ckpt ckpt --method ours --warmup 3 \\
        --lengths 256

Writes OUT/<method>-<GPUs>gpu-<N>.json for every length N.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

import common
from methods import COMPILE_MODE, COMPILE_MODES, METHODS, make_method


def measure(method, frames, warmup, repeats):
    """Times offline calls on `frames`; returns the measurements, or a note that the clip ran out of GPU memory."""
    torch.cuda.reset_peak_memory_stats()
    try:
        for _ in range(warmup):
            method.process_clip(frames, 0)
        seconds = [common.timed_call(lambda: method.process_clip(frames, 0))[1] for _ in range(repeats)]
    except torch.cuda.OutOfMemoryError:
        return {"out_of_memory": True}
    median = float(np.median(seconds))
    return {"seconds": seconds, "median_s": median, "frames_per_s": frames.shape[0] / median,
            "peak_gpu_memory_gb": torch.cuda.max_memory_allocated() / common.GB}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=common.HelpFormatter)
    parser.add_argument("--ckpt", default="ckpt",
                        help="folder holding model.safetensors + config.json, or a Hugging Face repo id")
    parser.add_argument("--method", required=True, choices=list(METHODS), help="method of methods.py")
    parser.add_argument("--video", default="benchmarks/videos/droid_rad_2023-11-18.mp4",
                        help="video, relative to the repository root or absolute")
    parser.add_argument("--lengths", type=int, nargs="+", default=[32, 64, 128, 256, 512],
                        help="clip lengths in frames, shortest first")
    parser.add_argument("--start-frame", type=int, default=0, help="first frame of every clip in the video")
    parser.add_argument("--warmup", type=int, default=1, help="untimed calls per length (compiled methods need 3)")
    parser.add_argument("--repeats", type=int, default=2, help="timed calls per length")
    parser.add_argument("--compile-mode", default=COMPILE_MODE, choices=COMPILE_MODES,
                        help="how ours is compiled (the default for every result of the suite); others ignore it")
    parser.add_argument("--out", type=Path, default=Path("results/length"), help="output folder")
    args = parser.parse_args()
    report = common.join_process_group()
    gpus = common.world_size()
    settings = common.load_settings()
    options = {"compile_mode": args.compile_mode} if args.method == "ours" else {}
    method = make_method(args.method, args.ckpt, settings, **options)
    complete = True
    for length in args.lengths:
        frames, _ = common.load_frames(args.video, settings, length, args.start_frame, frame_interval=1)
        record = {"method": args.method, "gpus": gpus, "video": args.video, "start_frame": args.start_frame,
                  "frames": length, "size": list(frames.shape[1:3]), "warmup": args.warmup, **options}
        if frames.shape[0] < length:
            record["skipped"] = f"the video has only {frames.shape[0]} frames from frame {args.start_frame}"
        else:
            record.update(measure(method, frames, args.warmup, args.repeats))
        complete = "median_s" in record
        if report:
            if complete:
                print(f"{args.method} on {gpus} GPU(s), {length} frames {tuple(record['size'])}: median "
                      f"{record['median_s']:.3f} s, {record['frames_per_s']:.2f} frames/s, peak "
                      f"{record['peak_gpu_memory_gb']:.1f} GB", flush=True)
            else:
                print(f"{args.method} on {gpus} GPU(s), {length} frames: "
                      f"{record.get('skipped') or 'out of GPU memory'}", flush=True)
            common.write_json(args.out / f"{args.method}-{gpus}gpu-{length}.json", record)
        if not complete:
            break
    if dist.is_initialized():
        dist.destroy_process_group()
    if not complete:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
