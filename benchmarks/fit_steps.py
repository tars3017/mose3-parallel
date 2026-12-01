"""The per-pixel SE(3) fit built up in steps, each a bar of the fit's ablation, on one GPU and one stream window.

    released         mose3.utils.per_point_se3: per chunk of query pixels the [pixels, references] softmax weights,
                     then a loop over the other frames, each a weighted covariance and its eigensolves
    one product      per chunk, the softmax weights times the value table of every frame at once (one matrix product),
                     then the released Horn solver on every frame's covariance, SOLVER_BATCH problems per call
    + Horn kernel    the same moments; Horn's 4 x 4 problems solved in registers by the release's kernel
    + fused moments  the release (mose3.parallel.se3): softmax and moments in one kernel, the weights never stored

Every step after the first uses the reference pixels and the centred value table of the release, so those steps differ
only in how the moments and the Horn solves are computed. Per step: time (median of --repeats calls after an untimed
one), GPU kernels, and the error against the float64 fit, reported as benchmarks/fit.py reports it.

    python benchmarks/fit_steps.py --ckpt ckpt --window 32

Writes OUT/result.json and prints one line per step.
"""

import argparse
from pathlib import Path

import torch

import common
from fit import errors
from mose3.parallel.se3 import EIG_JITTER, EIG_MIN_GAP, ReferencePool, horn_from_moments
from mose3.utils.per_point_se3 import fit_per_pixel_se3
from mose3.utils.se3_fit import solve_rotation_horn
from reference import CHUNK_PIXELS, fit_per_pixel_se3_float64

SOLVER_BATCH = 1 << 16    # Horn problems per call of the released solver: cuSOLVER rejects a batch of millions


def reference_pool(tracks, rigidity_emb, query_idx, num_reference_points):
    T, H, W, _ = tracks.shape
    reference_index = common.reference_pixels(H * W, num_reference_points, tracks.device)
    embedding = common.query_embedding(rigidity_emb, query_idx)
    pool = ReferencePool(embedding, reference_index, tracks.reshape(T, H * W, 3)[:, reference_index].contiguous(),
                         query_idx)
    return embedding, pool


def moments_one_product(embedding, pool, temperature):
    """Each pixel's moments as one matrix product per chunk of pixels, with the chunk's softmax weights stored."""
    chunks = []
    for start in range(0, embedding.shape[0], CHUNK_PIXELS):
        weights = torch.softmax(embedding[start:start + CHUNK_PIXELS] @ pool.embedding.T / temperature, dim=-1)
        chunks.append(weights @ pool.table)
    return torch.cat(chunks)


def solve_in_batches(covariance):
    """The released Horn solver on covariances [problems, 3, 3], SOLVER_BATCH problems per call."""
    parts = [solve_rotation_horn(covariance[start:start + SOLVER_BATCH], eig_min_gap=EIG_MIN_GAP, eig_jitter=EIG_JITTER)
             for start in range(0, covariance.shape[0], SOLVER_BATCH)]
    return {key: torch.cat([part[key] for part in parts]) for key in ("R", "quat", "ok")}


def horn_released_solver(moments, pool):
    """Horn's problem for every pixel and frame from the moments, with the released fit's solver."""
    T, P, query = pool.frames, moments.shape[0], pool.query_idx
    others = [t for t in range(T) if t != query]
    n = len(others)
    source_mean = moments[:, :3]
    target_mean = moments[:, 3:3 + 3 * n].reshape(P, n, 3)
    products = moments[:, 3 + 3 * n:].reshape(P, n, 3, 3)
    covariance = products - source_mean[:, None, :, None] * target_mean[:, :, None, :]
    horn = solve_in_batches(covariance.reshape(P * n, 3, 3))
    rotation = horn["R"].reshape(P, n, 3, 3)
    source_mean, target_mean = source_mean + pool.source_shift, target_mean + pool.target_shift[None]
    translation = target_mean - (rotation @ source_mean[:, None, :, None])[..., 0]
    quat = torch.zeros(T, P, 4, device=moments.device)
    trans = torch.zeros(T, P, 3, device=moments.device)
    ok = torch.zeros(T, P, device=moments.device, dtype=torch.bool)
    quat[query, :, 0] = 1.0
    ok[query] = True
    quat[others] = horn["quat"].reshape(P, n, 4).transpose(0, 1)
    trans[others] = translation.transpose(0, 1)
    ok[others] = (horn["ok"].reshape(P, n) & torch.isfinite(translation).all(dim=-1)).transpose(0, 1)
    return quat, trans, ok


def as_fit(quat, trans, ok, shape):
    T, H, W = shape
    return {"quat": quat.view(T, H, W, 4), "trans": trans.view(T, H, W, 3), "ok": ok.view(T, H, W)}


def steps(tracks, rigidity_emb, query_idx, num_reference_points, temperature):
    """The fits of the ablation, in order, as functions of no arguments returning {quat, trans, ok}."""
    shape = tracks.shape[:3]

    def one_product():
        embedding, pool = reference_pool(tracks, rigidity_emb, query_idx, num_reference_points)
        return as_fit(*horn_released_solver(moments_one_product(embedding, pool, temperature), pool), shape)

    def horn_kernel():
        embedding, pool = reference_pool(tracks, rigidity_emb, query_idx, num_reference_points)
        return as_fit(*horn_from_moments(moments_one_product(embedding, pool, temperature), pool), shape)

    return {"released": lambda: fit_per_pixel_se3(tracks, rigidity_emb, query_idx=query_idx,
                                                  num_ref_pts=num_reference_points, temperature=temperature),
            "one product": one_product,
            "+ Horn kernel": horn_kernel,
            "+ fused moments": lambda: common.attention_fit(tracks, rigidity_emb, query_idx, num_reference_points,
                                                          temperature)}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=common.HelpFormatter)
    parser.add_argument("--ckpt", default="ckpt",
                        help="folder holding model.safetensors + config.json, or a Hugging Face repo id")
    parser.add_argument("--profile", default="full", choices=common.PROFILES, help="profile holding the stream clip")
    parser.add_argument("--clip", default="spin", help="stream clip of the profile")
    parser.add_argument("--window", type=int, default=32, help="window length (the newest frame is the query)")
    parser.add_argument("--repeats", type=int, default=3, help="timed calls of each step")
    parser.add_argument("--out", type=Path, default=Path("results/fit_steps"), help="output folder")
    args = parser.parse_args()
    device = torch.device("cuda")
    config = common.load_config(args.profile)
    settings = config["settings"]
    K, temperature = settings["num_ref_pts"], settings["se3_temp"]
    entry = common.stream_entry(config, args.clip)
    frames, _ = common.stream_frames(entry, settings)
    query = args.window - 1
    out, tracks, _ = common.forward(common.load_model(args.ckpt, device), frames[:args.window], query, device)
    rigidity = out["rigidity_emb"][0].float()
    del out
    scene_size = common.extent(tracks[query].cpu())
    reference = fit_per_pixel_se3_float64(tracks, rigidity, query, K, temperature)
    result = {"profile": args.profile, "clip": args.clip, "window": args.window, "size": list(tracks.shape[1:3]),
              "references": K, "steps": {}}
    base = None
    for name, fit in steps(tracks, rigidity, query, K, temperature).items():
        seconds, outputs = common.median_seconds(fit, args.repeats)
        base = base or seconds
        result["steps"][name] = {"seconds": seconds, "speedup": base / seconds, "kernels": common.kernel_count(fit),
                                 "errors": errors(outputs, reference, query, scene_size)}
        print(f"  {name:<16} {seconds * 1e3:9.1f} ms ({base / seconds:5.1f}x, "
              f"{result['steps'][name]['kernels']:7d} kernels)", flush=True)
        del outputs
        torch.cuda.empty_cache()
    common.write_json(args.out / "result.json", result)
    print(f"wrote {args.out / 'result.json'}")


if __name__ == "__main__":
    main()
