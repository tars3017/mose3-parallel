"""Times and scores one method (methods.py) on one profile of the suite: offline, one whole clip at a time, and
stream, a new frame arriving at a time.

    python benchmarks/run.py --ckpt ckpt --method released --profile broad --save-samples
    torchrun --standalone --nproc_per_node 2 benchmarks/run.py --ckpt ckpt --method ours --profile broad --warmup 3

`ours` runs under torchrun, also on one GPU (--nproc_per_node 1): every process makes the same calls, and rank 0
times them, scores them against the reference answers (reference.py) and writes the results.

Offline: --warmup untimed calls per clip (the profile's `warmup` by default; the compiled methods need 3, as with
max-autotune the second call of a shape still compiles), then the profile's `repeats` timed calls, of which the
median counts. Stream: the first window and common.UNTIMED_PUSHES (2) new frames untimed, then the first window again
(timed on its own) and every new frame, timed one by one; the score is new frames over their total time.

Writes OUT/result.json and, with --save-samples, the outputs on the evaluation grid as OUT/samples.npz (for
compare.py); prints a summary.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

import common
from methods import METHODS, make_method


def load_reference(ref_root, config):
    """Returns the folder of the profile's reference answers after checking them against clips.json and their
    checksums."""
    ref_dir = Path(ref_root) / config["version"] / config["profile"]
    manifest_path = ref_dir / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"no reference answers in {ref_dir}: build them with benchmarks/reference.py --profile "
                         f"{config['profile']}")
    manifest = json.loads(manifest_path.read_text())
    if manifest["config"] != config:
        raise SystemExit(f"clips.json differs from the one the reference in {ref_dir} was built with; build the "
                         "reference again")
    for name, digest in manifest["files"].items():
        if common.sha256(ref_dir / name) != digest:
            raise SystemExit(f"reference file {ref_dir / name} is corrupted (checksum mismatch)")
    return ref_dir


def run_offline(method, config, ref_dir, report, samples):
    """Times and scores every offline clip; returns the results on the reporting process and None elsewhere."""
    results = {}
    for entry in config["offline"]:
        frames, _ = common.offline_frames(entry, config["settings"])
        T, H, W = frames.shape[:3]
        q = entry["query_idx"]
        for _ in range(config["warmup"]):
            method.process_clip(frames, q)
        seconds = []
        for _ in range(config["repeats"]):
            output, elapsed = common.timed_call(lambda: method.process_clip(frames, q))
            seconds.append(elapsed)
        if not report:
            continue
        common.check_output(output, T, H, W)
        ref = dict(np.load(ref_dir / f"offline_{entry['id']}.npz"))
        pred = common.sample(output, torch.from_numpy(ref["rows"]), torch.from_numpy(ref["cols"]))
        if samples is not None:
            samples.update({f"offline_{entry['id']}_{key}": value for key, value in pred.items()})
        median = float(np.median(seconds))
        results[entry["id"]] = {"frames": T, "size": [H, W], "seconds": seconds, "median_s": median,
                                "frames_per_s": T / median,
                                "accuracy": common.accuracy(pred, ref, q, float(ref["extent"]))}
        print(f"  offline {entry['id']}: {T} frames, median {median:.3f} s", flush=True)
    if not report:
        return None
    total = sum(r["median_s"] for r in results.values())
    return {"clips": results, "total_s": total, "frames_per_s": sum(r["frames"] for r in results.values()) / total}


def run_stream(method, config, ref_dir, report, samples):
    """Times and scores every stream clip; returns the results on the reporting process and None elsewhere."""
    results = {}
    for entry in config["stream"]:
        frames, _ = common.stream_frames(entry, config["settings"])
        window, steps = entry["window"], entry["steps"]
        H, W = frames.shape[1:3]
        method.stream_start(frames[:window])
        for step in range(1, min(common.UNTIMED_PUSHES, steps) + 1):
            method.stream_step(frames[window - 1 + step])
        if report:
            ref = dict(np.load(ref_dir / f"stream_{entry['id']}.npz"))
            rows, cols = torch.from_numpy(ref["rows"]), torch.from_numpy(ref["cols"])
        _, prefix_s = common.timed_call(lambda: method.stream_start(frames[:window]))
        step_s, per_step = [], []
        for step in range(1, steps + 1):
            output, elapsed = common.timed_call(lambda: method.stream_step(frames[window - 1 + step]))
            step_s.append(elapsed)
            if not report:
                continue
            common.check_output(output, window, H, W)
            step_ref = {key: ref[key][step - 1] for key in common.OUTPUT_KEYS}
            pred = common.sample(output, rows, cols)
            if samples is not None:
                samples.update({f"stream_{entry['id']}_{step}_{key}": value for key, value in pred.items()})
            per_step.append(common.accuracy(pred, step_ref, window - 1, float(ref["extent"][step - 1])))
        if not report:
            continue
        mean_accuracy = {key: float(np.mean([a[key] for a in per_step])) for key in per_step[0]}
        results[entry["id"]] = {"window": window, "steps": steps, "prefix_s": prefix_s, "step_s": step_s,
                                "mean_fps": steps / sum(step_s), "latency_p50_s": float(np.median(step_s)),
                                "latency_max_s": max(step_s), "accuracy_mean": mean_accuracy,
                                "accuracy_last": per_step[-1], "accuracy_per_step": per_step}
        print(f"  stream {entry['id']}: {steps} new frames, mean {steps / sum(step_s):.2f} frames/s", flush=True)
    return {"clips": results} if report else None


def summary(result):
    lines = [f"method {result['method']} on {result['gpus']} GPU(s) | profile {result['profile']} | "
             f"{result['environment']['gpu']}"]
    if "offline" in result:
        lines.append(f"{'offline clip':<28}{'frames':>7}{'median s':>10}{'track err p50/p99':>20}{'vis agree':>10}"
                     f"{'rot err p99/max deg':>21}")
        for clip, r in result["offline"]["clips"].items():
            a = r["accuracy"]
            lines.append(f"{clip:<28}{r['frames']:>7}{r['median_s']:>10.3f}{a['track_err_p50']:>11.2e}/"
                         f"{a['track_err_p99']:.2e}{a['vis_agree_pct']:>9.2f}%{a['rot_err_deg_p99']:>12.3f}/"
                         f"{a['rot_err_deg_max']:.2f}")
        lines.append(f"{'all clips':<28}{'':>7}{result['offline']['total_s']:>10.3f}")
    if "stream" in result:
        lines.append(f"{'stream clip':<28}{'window':>7}{'steps':>6}{'mean fps':>9}{'p50 s':>8}"
                     f"{'track err p50 (mean/last)':>27}{'rot err p99 (mean/last)':>25}")
        for clip, r in result["stream"]["clips"].items():
            m, last = r["accuracy_mean"], r["accuracy_last"]
            lines.append(f"{clip:<28}{r['window']:>7}{r['steps']:>6}{r['mean_fps']:>9.2f}{r['latency_p50_s']:>8.3f}"
                         f"{m['track_err_p50']:>17.2e}/{last['track_err_p50']:.2e}{m['rot_err_deg_p99']:>15.3f}/"
                         f"{last['rot_err_deg_p99']:.3f}")
    lines.append("track err = distance to the reference / scene size (after a global scale and shift); "
                 "rot err = angle between the per-pixel rotations")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=common.HelpFormatter)
    parser.add_argument("--ckpt", default="ckpt",
                        help="folder holding model.safetensors + config.json, or a Hugging Face repo id")
    parser.add_argument("--method", required=True, choices=list(METHODS), help="method of methods.py")
    parser.add_argument("--profile", default="quick", choices=common.PROFILES, help="profile of clips.json")
    parser.add_argument("--modes", nargs="+", default=["offline", "stream"], choices=["offline", "stream"],
                        help="parts of the benchmark to run")
    parser.add_argument("--ref", type=Path, default=Path("results/reference"),
                        help="reference answers (reference.py); holds <version>/<profile>/")
    parser.add_argument("--out", type=Path, help="output folder (default: results/run/<profile>/<method>-<GPUs>gpu)")
    parser.add_argument("--warmup", type=int, help="untimed calls per offline clip (default: the profile's)")
    parser.add_argument("--save-samples", action="store_true",
                        help="also write the outputs on the evaluation grid (samples.npz), to compare two runs")
    args = parser.parse_args()
    report = common.join_process_group()
    gpus = common.world_size()
    config = common.load_config(args.profile)
    ref_dir = load_reference(args.ref, config)  # on every GPU, so that a failed check stops all of them
    if args.warmup is not None:              # after the reference check, which compares the whole profile
        config["warmup"] = args.warmup
    out_dir = args.out or Path("results/run") / args.profile / f"{args.method}-{gpus}gpu"
    own_processes = common.process_ids()
    environment = common.environment(own_processes) if report else None
    if report and environment.get("other_gpu_processes"):
        print(f"WARNING: other processes on the GPUs, timings are not valid: {environment['other_gpu_processes']}")

    start = time.perf_counter()
    method = make_method(args.method, args.ckpt, config["settings"])
    result = {"benchmark": config["version"], "profile": args.profile, "method": args.method, "gpus": gpus,
              "warmup": config["warmup"], "repeats": config["repeats"], "setup_s": time.perf_counter() - start,
              "environment": environment}
    samples = {} if args.save_samples and report else None
    if "offline" in args.modes:
        result["offline"] = run_offline(method, config, ref_dir, report, samples)
    if "stream" in args.modes:
        result["stream"] = run_stream(method, config, ref_dir, report, samples)
    if dist.is_initialized():
        dist.destroy_process_group()
    if not report:
        return
    result["peak_gpu_memory_gb"] = torch.cuda.max_memory_allocated() / common.GB
    common.write_json(out_dir / "result.json", result)
    if samples is not None:
        np.savez_compressed(out_dir / "samples.npz", **samples)
    print(f"\n{summary(result)}\npeak GPU memory {result['peak_gpu_memory_gb']:.1f} GB | wrote "
          f"{out_dir / 'result.json'}")


if __name__ == "__main__":
    main()
