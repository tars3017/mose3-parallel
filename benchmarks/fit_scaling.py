"""How the fit's speedup over the released fit changes with the number of reference pixels and with the image
resolution, on one GPU and one stream window (the number of frames is covered by benchmarks/fit.py's windows).

The network runs once on the window; then the released fit (mose3.utils.per_point_se3) and the attention fit
(mose3.parallel.se3) are timed on its outputs: with every count of reference pixels in --references (0 = every
pixel of the query frame), and with the outputs subsampled to every s-th row and column for every s in --strides.
Times are medians of the timed calls after an untimed one.

    python benchmarks/fit_scaling.py --ckpt ckpt --references 2000 4000 12000 48000 0 --strides 4 3 2 1

Writes OUT/result.json and prints one line per setting.
"""

import argparse
from pathlib import Path

import torch

import common
from mose3.utils.per_point_se3 import fit_per_pixel_se3


def time_fits(tracks, rigidity_emb, query_idx, num_reference_points, temperature, repeats, released_repeats):
    released, _ = common.median_seconds(
        lambda: fit_per_pixel_se3(tracks, rigidity_emb, query_idx=query_idx, num_ref_pts=num_reference_points,
                                  temperature=temperature), released_repeats)
    ours, _ = common.median_seconds(
        lambda: common.attention_fit(tracks, rigidity_emb, query_idx, num_reference_points, temperature), repeats)
    torch.cuda.empty_cache()
    return {"released_s": released, "ours_s": ours, "speedup": released / ours}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=common.HelpFormatter)
    parser.add_argument("--ckpt", default="ckpt",
                        help="folder holding model.safetensors + config.json, or a Hugging Face repo id")
    parser.add_argument("--profile", default="full", choices=common.PROFILES, help="profile holding the stream clip")
    parser.add_argument("--clip", default="spin", help="stream clip of the profile")
    parser.add_argument("--window", type=int, default=32, help="window length (the newest frame is the query)")
    parser.add_argument("--references", type=int, nargs="+", default=[2000, 4000, 12000, 48000, 0],
                        help="reference pixels; 0 = every pixel of the query frame")
    parser.add_argument("--strides", type=int, nargs="+", default=[4, 3, 2, 1],
                        help="keep every s-th row and column of the outputs")
    parser.add_argument("--repeats", type=int, default=5, help="timed calls of the attention fit")
    parser.add_argument("--released-repeats", type=int, default=1,
                        help="timed calls of the released fit, which takes seconds per call")
    parser.add_argument("--out", type=Path, default=Path("results/fit_scaling"), help="output folder")
    args = parser.parse_args()
    device = torch.device("cuda")
    config = common.load_config(args.profile)
    settings = config["settings"]
    temperature = settings["se3_temp"]
    entry = common.stream_entry(config, args.clip)
    frames, _ = common.stream_frames(entry, settings)
    query = args.window - 1
    out, tracks, _ = common.forward(common.load_model(args.ckpt, device), frames[:args.window], query, device)
    rigidity = out["rigidity_emb"][0].float()
    del out
    H, W = tracks.shape[1:3]
    result = {"profile": args.profile, "clip": args.clip, "window": args.window, "size": [H, W],
              "references": [], "strides": []}
    for count in args.references:
        references = count or H * W
        row = {"references": references, **time_fits(tracks, rigidity, query, references, temperature, args.repeats,
                                                      args.released_repeats)}
        result["references"].append(row)
        print(f"  {references:7d} references: released {row['released_s']:8.3f} s, ours {row['ours_s']:7.3f} s "
              f"({row['speedup']:5.1f}x)", flush=True)
    for stride in args.strides:
        sub_tracks = tracks[:, ::stride, ::stride].contiguous()
        sub_rigidity = rigidity[:, ::stride, ::stride].contiguous()
        row = {"stride": stride, "size": list(sub_tracks.shape[1:3]),
               **time_fits(sub_tracks, sub_rigidity, query, settings["num_ref_pts"], temperature, args.repeats,
                           args.released_repeats)}
        result["strides"].append(row)
        print(f"  stride {stride} ({row['size'][0]} x {row['size'][1]}): released {row['released_s']:8.3f} s, "
              f"ours {row['ours_s']:7.3f} s ({row['speedup']:5.1f}x)", flush=True)
    common.write_json(args.out / "result.json", result)
    print(f"wrote {args.out / 'result.json'}")


if __name__ == "__main__":
    main()
