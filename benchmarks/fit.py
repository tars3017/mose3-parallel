"""The per-pixel SE(3) fit alone, on one GPU, for several window lengths: the released fit
(mose3.utils.per_point_se3) against the attention fit (mose3.parallel.se3, "ours").

The fit weights a pool of reference pixels by a softmax over each query pixel's rigidity-embedding similarities, and
needs from those weights only weighted averages of the references' coordinates and their products: the moments are
softmax(Q R^T / temperature) V, an attention with a value table of [references, 3 + 12 (T - 1)], followed by a 4 x 4
Horn solve per pixel and frame.

For every window of a stream clip (the newest frame is the query; the network under bf16 autocast, as inference.py)
this records each fit's time (median of --repeats calls after an untimed one), its number of GPU kernels, and its
error against the float64 fit of reference.py over the pixels both fits call valid, over all of them and over the
well-posed ones only (Horn top-gap ratio above WELL_POSED): the largest and the TAIL_PERCENTILE-th percentile rotation
error, the pixels whose rotation is off by more than SMALL_ERROR_DEG, and the largest translation error as a share
of the scene size.

    python benchmarks/fit.py --ckpt ckpt --windows 8 16 32 64

Writes OUT/result.json and prints one line per window and fit.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

import common
from mose3.utils.per_point_se3 import fit_per_pixel_se3
from reference import fit_per_pixel_se3_float64

WELL_POSED = 0.1            # Horn top-gap ratio above which a fit's rotation is unique
NEAR_DEGENERATE = 1e-2      # below this top-gap ratio, rounding alone can move a rotation by degrees
SMALL_ERROR_DEG = 0.1       # a rotation error a float32 fit should stay below where the rotation is well posed
TAIL_PERCENTILE = 99.9
TAIL_KEY = f"p{TAIL_PERCENTILE:g}_deg"
OVER_KEY = f"pixels_over_{SMALL_ERROR_DEG:g}_deg"


def rotation_summary(degrees):
    """Summarizes rotation errors: the largest, the tail percentile, and how many exceed SMALL_ERROR_DEG."""
    if degrees.size == 0:
        return {"max_deg": float("nan"), TAIL_KEY: float("nan"), OVER_KEY: 0}
    return {"max_deg": float(degrees.max()), TAIL_KEY: float(np.percentile(degrees, TAIL_PERCENTILE)),
            OVER_KEY: int((degrees > SMALL_ERROR_DEG).sum())}


def errors(fit, reference, query_idx, scene_size):
    """Compares a fit with the float64 fit over every frame but the query frame."""
    frames = [t for t in range(fit["quat"].shape[0]) if t != query_idx]
    valid = fit["ok"][frames].cpu() & reference["ok"][frames]
    rotation = common.rotation_degrees(fit["quat"][frames].cpu(), reference["quat"][frames])[valid].numpy()
    translation = ((fit["trans"][frames].cpu() - reference["trans"][frames]).norm(dim=-1)[valid] / scene_size).numpy()
    conditioning = reference["gap"][frames][valid].numpy()
    return {"all": rotation_summary(rotation), "well_posed": rotation_summary(rotation[conditioning > WELL_POSED]),
            "well_posed_pct": float(100 * (conditioning > WELL_POSED).mean()),
            "near_degenerate_pct": float(100 * (conditioning < NEAR_DEGENERATE).mean()),
            "translation_max": float(translation.max()) if translation.size else float("nan")}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=common.HelpFormatter)
    parser.add_argument("--ckpt", default="ckpt",
                        help="folder holding model.safetensors + config.json, or a Hugging Face repo id")
    parser.add_argument("--profile", default="full", choices=common.PROFILES, help="profile holding the stream clip")
    parser.add_argument("--clip", default="spin", help="stream clip of the profile")
    parser.add_argument("--windows", type=int, nargs="+", default=[8, 16, 32, 64], help="window lengths")
    parser.add_argument("--repeats", type=int, default=5, help="timed calls of the attention fit")
    parser.add_argument("--released-repeats", type=int, default=3,
                        help="timed calls of the released fit, which takes seconds per call")
    parser.add_argument("--out", type=Path, default=Path("results/fit"), help="output folder")
    args = parser.parse_args()
    device = torch.device("cuda")
    config = common.load_config(args.profile)
    settings = config["settings"]
    K, temperature = settings["num_ref_pts"], settings["se3_temp"]
    entry = common.stream_entry(config, args.clip)
    frames, _ = common.stream_frames(entry, settings)
    if max(args.windows) > frames.shape[0]:
        raise SystemExit(f"the clip has {frames.shape[0]} frames, fewer than the window {max(args.windows)}")
    model = common.load_model(args.ckpt, device)
    result = {"profile": args.profile, "clip": args.clip, "references": K, "windows": {}}
    for window in args.windows:
        query = window - 1
        out, tracks, _ = common.forward(model, frames[:window], query, device)
        rigidity = out["rigidity_emb"][0].float()
        del out
        scene_size = common.extent(tracks[query].cpu())
        reference = fit_per_pixel_se3_float64(tracks, rigidity, query, K, temperature)
        fits = {"released": (lambda: fit_per_pixel_se3(tracks, rigidity, query_idx=query, num_ref_pts=K,
                                                       temperature=temperature), args.released_repeats),
                "ours": (lambda: common.attention_fit(tracks, rigidity, query, K, temperature), args.repeats)}
        H, W = tracks.shape[1:3]
        print(f"window {window} ({H} x {W} pixels, {K} references):", flush=True)
        row = {"size": [H, W]}
        for name, (fit, repeats) in fits.items():
            seconds, outputs = common.median_seconds(fit, repeats)
            row[name] = {"seconds": seconds, "kernels": common.kernel_count(fit),
                         "errors": errors(outputs, reference, query, scene_size)}
            every, well_posed = row[name]["errors"]["all"], row[name]["errors"]["well_posed"]
            print(f"  {name:<9} {seconds * 1e3:9.1f} ms ({row['released']['seconds'] / seconds:5.1f}x, "
                  f"{row[name]['kernels']:7d} kernels) | vs float64: rot max {every['max_deg']:6.3f} deg "
                  f"(well-posed {well_posed['max_deg']:6.3f}), p{TAIL_PERCENTILE:g} {every[TAIL_KEY]:6.3f} deg, "
                  f"{every[OVER_KEY]} px over {SMALL_ERROR_DEG:g} deg ({well_posed[OVER_KEY]} well-posed), "
                  f"trans max {row[name]['errors']['translation_max']:.1e}", flush=True)
            del outputs
        result["windows"][window] = row
        del tracks, rigidity, reference
        torch.cuda.empty_cache()
    common.write_json(args.out / "result.json", result)
    print(f"wrote {args.out / 'result.json'}")


if __name__ == "__main__":
    main()
