"""What re-partitioning the per-pixel SE(3) fit by image rows gains end to end, against keeping the frame partition
of the transformer for the fit too, on the GPUs it is launched with.

`ours` streams a window of each length in `--windows`, and every new frame is timed with the fit divided two ways, in
alternating order with the same compiled model, exchanges and synchronization included:

    rows     the release: the reference points' tracks of every frame are gathered on every GPU (K x frames x 3), and
             each GPU fits its share of the query frame's image rows against every frame
    frames   the frame partition: only the query frame's reference points are shared (K x 3), and each GPU fits every
             query pixel against its own frames

A step's time is the slowest GPU's; outputs are gathered on rank 0 and copied to host memory within it. Per window:
frames against rows on the same window, output by output, next to rows against rows (each pixel's sums are the same,
so the two should differ no more than two runs of rows); the difference in time per new frame as a share of rows',
with a 95% interval over the paired rounds; the fit alone on the slowest GPU (median), from CUDA events around it; and
the switch between the stages on each GPU (median): from the end of the transformer to the start of the fit, the
exchanges that give every GPU the fit's inputs (the first frame's pose, the query frame's rigidity embedding, and the
reference points' tracks of every frame for rows or of the query frame for frames).

With --offline, each timed call is instead the whole window processed from scratch as one clip (every frame encoded),
with its first frame as the query, as run.py's offline clips. On one GPU the two partitions are the same computation:
rows is the one-GPU time that more GPUs are compared with, and its difference from frames is the timing's own noise.

Both partitions run the same moments kernel in the fit, its column blocks chosen by --moments-tile
(common.MOMENTS_TILES): the release's 128 columns, or blocks tuned for each table's size. The frames partition's tables
are narrow (3 + 12 columns per frame of a GPU), so with the release's blocks most of what it computes is padding.

    torchrun --standalone --nproc_per_node 2 benchmarks/repartition.py --ckpt ckpt --windows 16 32
    torchrun --standalone --nproc_per_node 2 benchmarks/repartition.py --ckpt ckpt --windows 16 --offline \
        --moments-tile tuned

Writes OUT/result-<GPUs>gpus.json (with --offline, OUT/result-<GPUs>gpus-offline.json).
"""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import common
from methods import COMPILE_MODE, COMPILE_MODES, Ours
from mose3.parallel import SplitStream
from mose3.parallel import frames as frames_module
from mose3.parallel.se3 import ReferencePool, fit_pixel_rows

EXTRA_FRAMES = 16             # frames after the window that the pushes cycle through
WARM_CALLS = 3                # untimed calls per partition and window (the first ones compile)
Z_95 = 1.96
ROWS = {"share": frames_module.share_reference_tracks, "fit": frames_module.fit_split_se3,
        "se3_keys": frames_module.SE3_KEYS}
current = {"query": None, "fit_events": None, "transformer_end": None}


def share_query_reference_tracks(tracks, split, num_reference_points=12000):
    """The reference pixels, picked as the release picks them; their tracks in this GPU's frames, and in the query
    frame, sent by the GPU that holds it."""
    frames, H, W, _ = tracks.shape
    P = H * W
    generator = torch.Generator(device=tracks.device)
    generator.manual_seed(0)
    reference_index = torch.randperm(P, generator=generator, device=tracks.device)[:min(num_reference_points, P)]
    own = tracks.reshape(frames, P, 3)[:, reference_index].contiguous()
    query = current["query"]
    if query in split.frames:
        query_tracks = own[query - split.frames.start].clone()
    else:
        query_tracks = own.new_empty(own.shape[1:])
    dist.broadcast(query_tracks, src=split.owner(query), group=split.group)
    return reference_index, (own, query_tracks)


def fit_own_frames(reference_index, reference_tracks, query_embedding, query_idx, split, temperature=0.01, chunks=1):
    """Fits every query pixel against this GPU's frames, as fit_split_se3 yields its share: one run, shaped [frames of
    this GPU, H, W, ...]."""
    own, query_tracks = reference_tracks
    H, W, _ = query_embedding.shape
    embedding = F.normalize(query_embedding.reshape(H * W, -1).float(), dim=-1, eps=1e-6)
    frames = split.frames
    if query_idx in frames:
        tracks, position, borrowed = own, query_idx - frames.start, None
    elif query_idx < frames.start:
        tracks, position, borrowed = torch.cat([query_tracks[None], own]), 0, 0
    else:
        tracks, position, borrowed = torch.cat([own, query_tracks[None]]), own.shape[0], own.shape[0]
    pool = ReferencePool(embedding, reference_index, tracks.contiguous(), position)
    quat, trans, ok = fit_pixel_rows(embedding, pool, slice(0, H * W), temperature)
    if borrowed is not None:                      # the query frame is another GPU's: its entries are not this GPU's
        keep = [t for t in range(quat.shape[0]) if t != borrowed]
        quat, trans, ok = quat[keep], trans[keep], ok[keep]
    yield 0, quat.view(-1, H, W, 4), trans.view(-1, H, W, 3), ok.view(-1, H, W)


def with_end_event(forward):
    """Wraps the transformer's forward so that a CUDA event marks its end, where the switch to the fit starts."""
    def forward_then_mark(*args, **kwargs):
        out = forward(*args, **kwargs)
        current["transformer_end"] = torch.cuda.Event(enable_timing=True)
        current["transformer_end"].record()
        return out
    return forward_then_mark


def with_fit_events(fit):
    """Wraps a fit so that CUDA events bracket it; while `current["fit_events"]` is a list, appends the transformer's
    end event, the fit's start and its end."""
    def timed_fit(*args, **kwargs):
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        parts = list(fit(*args, **kwargs))
        stop.record()
        if current["fit_events"] is not None:
            current["fit_events"].append((current["transformer_end"], start, stop))
        yield from parts
    return timed_fit


def use(partition):
    """Makes the release divide the fit by `partition` (rows or frames)."""
    if partition == "rows":
        frames_module.share_reference_tracks = ROWS["share"]
        frames_module.fit_split_se3 = with_fit_events(ROWS["fit"])
        frames_module.SE3_KEYS = ROWS["se3_keys"]
    else:
        frames_module.share_reference_tracks = share_query_reference_tracks
        frames_module.fit_split_se3 = with_fit_events(fit_own_frames)
        frames_module.SE3_KEYS = ()               # the SE(3) outputs are then gathered by frames, as the others


def to_host(outputs):
    return None if outputs is None else {key: value.cpu() for key, value in outputs.items()}


def median_ms_per_gpu(intervals):
    """The median milliseconds between the CUDA events of each pair on this GPU, gathered from every GPU in rank
    order."""
    torch.cuda.synchronize()
    median = torch.tensor([float(np.median([start.elapsed_time(stop) for start, stop in intervals]))], device="cuda")
    medians = [torch.empty_like(median) for _ in range(dist.get_world_size())]
    dist.all_gather(medians, median)
    return [value.item() for value in medians]


def differences(a, b):
    """Per output, whether a and b are identical and their largest difference; and the rotation difference in
    degrees where both fits are valid."""
    result = {key: {"identical": bool(torch.equal(a[key], b[key])),
                    "largest_difference": float((a[key].float() - b[key].float()).abs().max())} for key in sorted(a)}
    both = a["se3_ok"] & b["se3_ok"]
    rotation = common.rotation_degrees(a["se3_quat"][both], b["se3_quat"][both]).numpy()
    result["rotation_deg"] = {"p99": float(np.percentile(rotation, 99)), "largest": float(rotation.max())}
    return result


def compare_partitions(engine, frames_u8, window, report):
    """Runs the same window with rows, frames and rows again, after an untimed call that compiles for it; on rank 0,
    frames against rows next to rows against rows (the run-to-run rounding)."""
    use("rows")
    engine.start(frames_u8[:window], current["query"])
    outputs = []
    for partition in ("rows", "frames", "rows"):
        use(partition)
        outputs.append(to_host(engine.start(frames_u8[:window], current["query"])))
    use("rows")
    if not report:
        return None
    rows, frames, rows_again = outputs
    return {"frames_vs_rows": differences(rows, frames), "rows_vs_rows": differences(rows, rows_again)}


def time_partitions(engine, frames_u8, window, rounds, offline):
    """Seconds per call and fit events of each partition, `rounds` paired rounds, the order reversed every other
    round; a call is a new stream frame, or with `offline` the whole window from scratch."""
    def call(step):
        if offline:
            return to_host(engine.start(frames_u8[:window], current["query"]))
        return to_host(engine.push(frames_u8[window + step % (frames_u8.shape[0] - window)]))

    use("rows")
    engine.start(frames_u8[:window], current["query"])
    step = 0
    for _ in range(WARM_CALLS):
        for partition in ("rows", "frames"):
            use(partition)
            call(step)
        step += 1
    seconds, fit_events = {"rows": [], "frames": []}, {"rows": [], "frames": []}
    for round_index in range(rounds):
        for partition in ("rows", "frames") if round_index % 2 == 0 else ("frames", "rows"):
            use(partition)
            current["fit_events"] = fit_events[partition]
            seconds[partition].append(common.slowest_seconds(lambda: call(step)))
            current["fit_events"] = None
        step += 1
    use("rows")
    return {partition: np.array(values) for partition, values in seconds.items()}, fit_events


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=common.HelpFormatter)
    parser.add_argument("--ckpt", default="ckpt",
                        help="folder holding model.safetensors + config.json, or a Hugging Face repo id")
    parser.add_argument("--video", default="examples/spin.mp4", help="video the windows are read from")
    parser.add_argument("--windows", type=int, nargs="+", default=[16, 32], help="window lengths in frames")
    parser.add_argument("--rounds", type=int, default=20, help="paired timed rounds per window")
    parser.add_argument("--offline", action="store_true",
                        help="time whole clips of the window's frames (first frame the query), not new stream frames")
    parser.add_argument("--compile-mode", default=COMPILE_MODE, choices=COMPILE_MODES,
                        help="how ours is compiled (the default for every result of the suite)")
    parser.add_argument("--moments-tile", default="release", choices=common.MOMENTS_TILES,
                        help="column blocks of the fit's moments kernel, for both partitions")
    parser.add_argument("--out", type=Path, default=Path("results/repartition"), help="output folder")
    args = parser.parse_args()
    common.use_moments_tile(args.moments_tile)
    report = common.join_process_group()
    gpus = common.world_size()
    settings = common.load_settings()
    model = Ours(args.ckpt, settings, compile_mode=args.compile_mode).engine.model
    model.forward_encoded = with_end_event(model.forward_encoded)
    engine = SplitStream(model, num_reference_points=settings["num_ref_pts"], temperature=settings["se3_temp"])

    unit = "clip" if args.offline else "frame"
    windows = {}
    for window in args.windows:
        current["query"] = 0 if args.offline else window - 1
        frames_u8 = common.load_frames(args.video, settings, window + EXTRA_FRAMES, frame_interval=1)[0]
        compared = compare_partitions(engine, frames_u8, window, report)
        seconds, fit_events = time_partitions(engine, frames_u8, window, args.rounds, args.offline)
        difference = seconds["frames"] - seconds["rows"]
        windows[window] = {
            "frames_per_gpu": window / gpus, "outputs_compared": compared,
            f"ms_per_{unit}": {partition: 1e3 * values.mean() for partition, values in seconds.items()},
            "frames_vs_rows_pct": 100 * difference.mean() / seconds["rows"].mean(),
            "interval_pct": 100 * Z_95 * difference.std(ddof=1) / math.sqrt(len(difference)) / seconds["rows"].mean(),
            "fit_ms_slowest_gpu": {partition: max(median_ms_per_gpu([(start, stop) for _, start, stop in events]))
                                   for partition, events in fit_events.items()},
            "switch_ms_per_gpu": {partition: median_ms_per_gpu([(end, start) for end, start, _ in events])
                                  for partition, events in fit_events.items()}}
        if report:
            row = windows[window]
            print(f"window {window} on {gpus} GPUs ({row['frames_per_gpu']:g} frames per GPU): rows "
                  f"{row[f'ms_per_{unit}']['rows']:.1f} ms, frames {row[f'ms_per_{unit}']['frames']:.1f} ms per "
                  f"{unit} ({row['frames_vs_rows_pct']:+.2f}% +-{row['interval_pct']:.2f}); fit alone on the slowest "
                  f"GPU: rows {row['fit_ms_slowest_gpu']['rows']:.1f} ms, frames "
                  f"{row['fit_ms_slowest_gpu']['frames']:.1f} ms", flush=True)
            switch = {partition: " / ".join(f"{ms:.2f}" for ms in values)
                      for partition, values in row["switch_ms_per_gpu"].items()}
            print(f"  switch from the transformer to the fit, ms on each GPU: rows {switch['rows']}, frames "
                  f"{switch['frames']}", flush=True)
            for pair, entry in compared.items():
                differing = [key for key in common.OUTPUT_KEYS if not entry[key]["identical"]]
                print(f"  {pair}: differing outputs {differing or 'none'}, tracks up to "
                      f"{entry['tracks']['largest_difference']:.2e}, rotation p99 {entry['rotation_deg']['p99']:.3f} "
                      f"deg (largest {entry['rotation_deg']['largest']:.2f})", flush=True)
    environment = common.environment(common.process_ids())
    dist.destroy_process_group()
    if not report:
        return
    path = args.out / f"result-{gpus}gpus{'-offline' if args.offline else ''}.json"
    common.write_json(path, {"gpus": gpus, "video": args.video, "offline": args.offline, "rounds": args.rounds,
                             "compile_mode": args.compile_mode, "moments_tile": args.moments_tile, "windows": windows,
                             "environment": environment})
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
