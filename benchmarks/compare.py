"""Compares two runs of run.py clip by clip, for example ours on two GPUs against ours on one GPU, or ours against
the released code, from the outputs both saved on the evaluation grid (run.py --save-samples).

Run B is scored with the benchmark's accuracy measure (`common.accuracy`), run A taking the place of the reference:
tracks after a global scale and shift as a share of the scene size, visibility agreement, and the rotation angle
between the two SE(3) fits where both are valid. Stream clips are summarized over their steps (the median step and
the worst step).

    python benchmarks/compare.py results/run/broad/ours-1gpu results/run/broad/ours-2gpu

Writes OUT/<profile>/<B>_vs_<A>.json and prints one line per clip.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import common


def outputs(samples, prefix):
    return {key: samples[f"{prefix}_{key}"] for key in common.OUTPUT_KEYS}


def compare_offline(a, b, config, ref_dir):
    rows = {}
    for entry in config["offline"]:
        prefix = f"offline_{entry['id']}"
        if f"{prefix}_tracks" not in a.files or f"{prefix}_tracks" not in b.files:
            continue
        scene_size = float(np.load(ref_dir / f"{prefix}.npz")["extent"])
        rows[prefix] = common.accuracy(outputs(b, prefix), outputs(a, prefix), entry["query_idx"], scene_size)
    return rows


def compare_stream(a, b, config, ref_dir):
    rows = {}
    for entry in config["stream"]:
        prefixes = {step: f"stream_{entry['id']}_{step}" for step in range(1, entry["steps"] + 1)}
        steps = [step for step, prefix in prefixes.items()
                 if f"{prefix}_tracks" in a.files and f"{prefix}_tracks" in b.files]
        if not steps:
            continue
        scene_sizes = np.load(ref_dir / f"stream_{entry['id']}.npz")["extent"]
        per_step = [common.accuracy(outputs(b, prefixes[step]), outputs(a, prefixes[step]), entry["window"] - 1,
                                    float(scene_sizes[step - 1])) for step in steps]
        rows[f"stream_{entry['id']}"] = {
            **{f"median_step_{key}": float(np.median([p[key] for p in per_step])) for key in per_step[0]},
            **{f"worst_step_{key}": float(np.max([p[key] for p in per_step]))
               for key in ("track_err_p99", "rot_err_deg_p99", "rot_err_deg_max", "se3_ok_mismatch_pct")},
            "worst_step_vis_agree_pct": float(np.min([p["vis_agree_pct"] for p in per_step]))}
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=common.HelpFormatter)
    parser.add_argument("a", type=Path, help="run folder of run.py (result.json, samples.npz): the baseline")
    parser.add_argument("b", type=Path, help="run folder of run.py: the run compared with A")
    parser.add_argument("--ref", type=Path, default=Path("results/reference"),
                        help="reference answers (for the scene sizes); holds <version>/<profile>/")
    parser.add_argument("--out", type=Path, default=Path("results/compare"), help="output folder")
    args = parser.parse_args()
    profiles = {json.loads((run / "result.json").read_text())["profile"] for run in (args.a, args.b)}
    if len(profiles) != 1:
        raise SystemExit(f"the two runs are of different profiles: {sorted(profiles)}")
    config = common.load_config(profiles.pop())
    ref_dir = args.ref / config["version"] / config["profile"]
    a, b = np.load(args.a / "samples.npz"), np.load(args.b / "samples.npz")
    rows = {**compare_offline(a, b, config, ref_dir), **compare_stream(a, b, config, ref_dir)}
    for name, row in rows.items():
        if name.startswith("offline"):
            print(f"{name:<44} track p99 {row['track_err_p99']:.2e} | vis agree {row['vis_agree_pct']:6.2f}% | "
                  f"rot p99 {row['rot_err_deg_p99']:6.3f} deg | ok mismatch {row['se3_ok_mismatch_pct']:.2f}%")
        else:
            print(f"{name:<44} track p99 {row['median_step_track_err_p99']:.2e} (worst "
                  f"{row['worst_step_track_err_p99']:.2e}) | vis agree {row['median_step_vis_agree_pct']:6.2f}% | "
                  f"rot p99 {row['median_step_rot_err_deg_p99']:6.3f} deg (worst "
                  f"{row['worst_step_rot_err_deg_p99']:6.3f})")
    path = args.out / config["profile"] / f"{args.b.name}_vs_{args.a.name}.json"
    common.write_json(path, {"a": str(args.a), "b": str(args.b), "profile": config["profile"], "clips": rows})
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
