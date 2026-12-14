"""Should the SE(3) fit keep the network's division of the frames among the GPUs, or divide the query pixels? The
fit's work per GPU for P GPUs, measured on one GPU: the fit exchanges only the reference pixels' tracks (a few
megabytes), so its time on P GPUs is its compute.

    pixel partition (the release)  each GPU fits 1/P of the query pixels against every frame
    frame partition                each GPU fits every query pixel against its 1/P of the frames, so it forms every
                                   pixel's softmax weights over all the reference pixels, as every other GPU does

Both partitions run the same moments kernel, its column blocks chosen by --moments-tile (common.MOMENTS_TILES): the
release's 128 columns, or blocks tuned for each table's size. A frame partition's table is narrow (3 + 12 columns per
frame), so with the release's blocks most of what it computes is padding. With tuned blocks, every fit is also checked
to give the same outputs as with the release's.

For a window of each stream clip (the network on one GPU under bf16 autocast, the newest frame being the query),
records the per-GPU fit time of both partitions for every GPU count (median of --repeats calls after an untimed one).

    python benchmarks/partition.py --ckpt ckpt --clips spin droid_open_door --moments-tile tuned

Writes OUT/result.json and prints one line per clip and GPU count.
"""

import argparse
from functools import partial
from pathlib import Path

import torch

import common
from mose3.parallel.se3 import ReferencePool, fit_pixel_rows


def same_as_release_tile(fit, tile):
    """Whether `fit()` gives the same outputs with the release's moments kernel as with `tile`."""
    common.use_moments_tile("release")
    release = fit()
    common.use_moments_tile(tile)
    return all(torch.equal(a, b) for a, b in zip(fit(), release))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=common.HelpFormatter)
    parser.add_argument("--ckpt", default="ckpt",
                        help="folder holding model.safetensors + config.json, or a Hugging Face repo id")
    parser.add_argument("--profile", default="full", choices=common.PROFILES, help="profile holding the stream clips")
    parser.add_argument("--clips", nargs="+", default=["spin", "droid_open_door"], help="stream clips of the profile")
    parser.add_argument("--window", type=int, default=32, help="frames of the window")
    parser.add_argument("--gpus", type=int, nargs="+", default=[1, 2, 4, 8, 16],
                        help="GPU counts whose per-GPU share of the fit is timed (one GPU runs each share)")
    parser.add_argument("--repeats", type=int, default=5, help="timed calls of each fit")
    parser.add_argument("--moments-tile", default="release", choices=common.MOMENTS_TILES,
                        help="column blocks of the fit's moments kernel, for both partitions")
    parser.add_argument("--out", type=Path, default=Path("results/partition"), help="output folder")
    args = parser.parse_args()
    common.use_moments_tile(args.moments_tile)
    device = torch.device("cuda")
    config = common.load_config(args.profile)
    settings = config["settings"]
    K, temperature = settings["num_ref_pts"], settings["se3_temp"]
    model = common.load_model(args.ckpt, device)
    result = {"profile": args.profile, "window": args.window, "references": K, "moments_tile": args.moments_tile,
              "clips": {}}
    for clip in args.clips:
        frames = common.stream_frames(common.stream_entry(config, clip), settings)[0][:args.window]
        T = frames.shape[0]
        query = T - 1
        out, tracks, _ = common.forward(model, frames, query, device)
        H, W = tracks.shape[1:3]
        P = H * W
        embedding = common.query_embedding(out["rigidity_emb"][0].float(), query)
        del out
        reference_index = common.reference_pixels(P, K, device)
        reference_tracks = tracks.reshape(T, P, 3)[:, reference_index].contiguous()
        every_frame = ReferencePool(embedding, reference_index, reference_tracks, query)
        others = [t for t in range(T) if t != query]
        print(f"{clip}: {T} frames, {H} x {W} pixels, {K} references", flush=True)
        rows = []
        for gpus in args.gpus:
            share = others[:-(-len(others) // gpus)]                 # this GPU's frames (rounded up), and the query
            kept = sorted(share + [query])
            own_frames = ReferencePool(embedding, reference_index, reference_tracks[kept], kept.index(query))
            pixel_fit = partial(fit_pixel_rows, embedding, every_frame, slice(0, P // gpus), temperature)
            frame_fit = partial(fit_pixel_rows, embedding, own_frames, slice(0, P), temperature)
            by_pixels, _ = common.median_seconds(pixel_fit, args.repeats)
            by_frames, _ = common.median_seconds(frame_fit, args.repeats)
            row = {"gpus": gpus, "pixel_partition_s": by_pixels, "frame_partition_s": by_frames,
                   "frames_per_gpu": len(share)}
            check = ""
            if args.moments_tile != "release":
                row["same_outputs_as_release_tile"] = {"pixel": same_as_release_tile(pixel_fit, args.moments_tile),
                                                       "frame": same_as_release_tile(frame_fit, args.moments_tile)}
                check = f" | same outputs as the release's tile: {row['same_outputs_as_release_tile']}"
            rows.append(row)
            print(f"  P = {gpus:2d}: pixel partition {by_pixels * 1e3:7.2f} ms | frame partition "
                  f"{by_frames * 1e3:7.2f} ms ({len(share)} frames per GPU) | frame / pixel "
                  f"{by_frames / by_pixels:4.2f}x{check}", flush=True)
        result["clips"][clip] = {"frames": T, "size": [H, W], "by_gpus": rows}
        del tracks, embedding, reference_tracks, every_frame, own_frames, pixel_fit, frame_fit
        torch.cuda.empty_cache()
    common.write_json(args.out / "result.json", result)
    print(f"wrote {args.out / 'result.json'}")


if __name__ == "__main__":
    main()
