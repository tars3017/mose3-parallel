"""Where the released code's time goes, clip by clip, on one GPU: the network (inference.py's forward pass under bf16
autocast) and the per-pixel SE(3) fit (mose3.utils.per_point_se3), timed apart on every offline clip of a profile
(median of --repeats calls after an untimed one), with the fit's number of GPU kernels.

    python benchmarks/breakdown.py --ckpt ckpt --profile broad

Writes OUT/result.json and prints one line per clip.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

import common
from mose3.utils.per_point_se3 import fit_per_pixel_se3


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=common.HelpFormatter)
    parser.add_argument("--ckpt", default="ckpt",
                        help="folder holding model.safetensors + config.json, or a Hugging Face repo id")
    parser.add_argument("--profile", default="broad", choices=common.PROFILES, help="profile of clips.json")
    parser.add_argument("--repeats", type=int, default=2, help="timed calls of each part per clip")
    parser.add_argument("--out", type=Path, default=Path("results/breakdown"), help="output folder")
    args = parser.parse_args()
    device = torch.device("cuda")
    config = common.load_config(args.profile)
    settings = config["settings"]
    model = common.load_model(args.ckpt, device)
    clips = {}
    for entry in config["offline"]:
        frames, _ = common.offline_frames(entry, settings)
        q = entry["query_idx"]
        network_s, (out, tracks, _) = common.median_seconds(lambda: common.forward(model, frames, q, device),
                                                            args.repeats)
        rigidity = out["rigidity_emb"][0].float()
        del out

        def fit():
            return fit_per_pixel_se3(tracks, rigidity, query_idx=q, num_ref_pts=settings["num_ref_pts"],
                                     temperature=settings["se3_temp"], sigma_px=settings["se3_sigma_px"])

        fit_s, _ = common.median_seconds(fit, args.repeats)
        clips[entry["id"]] = {"frames": int(frames.shape[0]), "size": list(frames.shape[1:3]), "network_s": network_s,
                              "fit_s": fit_s, "fit_kernels": common.kernel_count(fit)}
        c = clips[entry["id"]]
        print(f"{entry['id']:<28} {c['frames']} frames {c['size'][0]}x{c['size'][1]}: network {network_s:6.3f} s | "
              f"fit {fit_s:6.3f} s ({100 * fit_s / (fit_s + network_s):4.1f}%, {c['fit_kernels']} kernels)",
              flush=True)
        del tracks, rigidity
        torch.cuda.empty_cache()
    shares = [c["fit_s"] / (c["fit_s"] + c["network_s"]) for c in clips.values()]
    print(f"fit share over {len(clips)} clips: median {100 * np.median(shares):.1f}%, range "
          f"{100 * min(shares):.1f}-{100 * max(shares):.1f}%")
    common.write_json(args.out / "result.json", {"profile": args.profile, "clips": clips})
    print(f"wrote {args.out / 'result.json'}")


if __name__ == "__main__":
    main()
