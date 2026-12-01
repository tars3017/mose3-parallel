"""Builds the reference answers of one profile: the released model's computation in high precision.

The network runs in float32 (inference.py runs it under bf16 autocast) and the per-pixel SE(3) fit of the paper
(Eq. 1-2, 10-11) in float64 (the released fit, in float32, rounds by up to several degrees where a rotation is
ill-posed). Every method, the released one included, is scored against these answers.

They are stored on the evaluation grid under OUT/<version>/<profile>/: one file per offline clip, one per stream clip
with an answer for every new frame (its window, the newest frame being the query), and manifest.json with the
profile and every file's checksum once every clip is there (run.py checks both). An existing reference is never
overwritten: --resume completes it, keeping the clips already written (after a stopped run, or from a second process
on another GPU started with --reverse).

    python benchmarks/reference.py --ckpt ckpt --profile broad
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import common
from mose3.parallel.se3 import EIG_JITTER, EIG_MIN_GAP
from mose3.utils.se3_fit import solve_rotation_horn

CHUNK_PIXELS = 4096     # query pixels whose weights over the reference pixels are held at once, as the released fit


@torch.no_grad()
def fit_per_pixel_se3_float64(tracks, rigidity_emb, query_idx, num_ref_pts, temperature, chunk_size=CHUNK_PIXELS):
    """Fits the per-pixel SE(3) of the query frame to every frame in float64.

    The released fit's weights, reference pixels and Horn solver, in float64 and with the cross-covariance formed
    around the weighted centroids (the paper's Eq. 10), so that rounding is negligible.

    Args:
        tracks: [T, H, W, 3] tracks of the query pixels in the first camera's coordinates.
        rigidity_emb: [T, H, W, D] rigidity embeddings; only the query frame's is used.

    Returns:
        CPU tensors: `quat` [T, H, W, 4] (w x y z), `trans` [T, H, W, 3], `ok` [T, H, W], and `gap` [T, H, W], the
        Horn matrix's top eigenvalue gap over its largest eigenvalue: near 0 the rotation is ill-posed, and any
        rounding can move it by degrees.
    """
    device, dtype = tracks.device, torch.float64
    T, H, W, _ = tracks.shape
    P = H * W
    source = tracks[query_idx].reshape(P, 3).to(dtype)
    embedding = common.query_embedding(rigidity_emb, query_idx).to(dtype)
    reference_index = common.reference_pixels(P, num_ref_pts, device)
    others = torch.tensor([t for t in range(T) if t != query_idx], device=device)
    reference_source = source[reference_index]                                                 # [K, 3]
    reference_target = tracks[others].reshape(len(others), P, 3).to(dtype)[:, reference_index]  # [T - 1, K, 3]
    reference_embedding = embedding[reference_index]

    quat = torch.zeros(T, P, 4, dtype=torch.float32, device=device)
    trans = torch.zeros(T, P, 3, dtype=torch.float32, device=device)
    ok = torch.zeros(T, P, dtype=torch.bool, device=device)
    gap = torch.ones(T, P, dtype=torch.float32, device=device)
    quat[query_idx, :, 0] = 1.0
    ok[query_idx] = True
    # The covariance around the weighted centroids (Eq. 10), expanded around fixed shifts (the pool's means) so that
    # every frame is one matrix product: sum_v w_v (s_v - s_mean)(t_v - t_mean)^T = sum_v w_v s'_v t'_v^T -
    # s'_mean t'_mean^T, with s' = s - source_shift and t' = t - target_shift.
    others_count, K = len(others), len(reference_index)
    source_shift, target_shift = reference_source.mean(0), reference_target.mean(1)            # [3], [T - 1, 3]
    s, d = reference_source - source_shift, reference_target - target_shift[:, None]
    table = torch.cat([s, d.permute(1, 0, 2).reshape(K, 3 * others_count),
                       (s[None, :, :, None] * d[:, :, None, :]).permute(1, 0, 2, 3).reshape(K, 9 * others_count)], 1)
    for start in range(0, P, chunk_size):
        weights = F.softmax(embedding[start:start + chunk_size] @ reference_embedding.T / temperature, dim=-1)
        weights = weights / weights.sum(-1, keepdim=True)
        moments = weights @ table
        C = len(weights)
        source_mean = moments[:, :3]
        target_mean = moments[:, 3:3 + 3 * others_count].reshape(C, others_count, 3)
        outer = moments[:, 3 + 3 * others_count:].reshape(C, others_count, 3, 3)
        cov = (outer - source_mean[:, None, :, None] * target_mean[:, :, None, :]).reshape(C * others_count, 3, 3)
        horn = solve_rotation_horn(cov, eig_min_gap=EIG_MIN_GAP, eig_jitter=EIG_JITTER)
        R = horn["R"].reshape(C, others_count, 3, 3)
        source_mean = source_mean + source_shift
        target_mean = target_mean + target_shift[None]
        translation = target_mean - (R @ source_mean[:, None, :, None])[..., 0]                # Eq. 11
        quat[others, start:start + C] = horn["quat"].reshape(C, others_count, 4).transpose(0, 1).float()
        trans[others, start:start + C] = translation.transpose(0, 1).float()
        ok[others, start:start + C] = (horn["ok"].reshape(C, others_count)
                                       & torch.isfinite(translation).all(-1)).transpose(0, 1)
        gap[others, start:start + C] = horn["raw_top_gap_ratio"].reshape(C, others_count).transpose(0, 1).float()
    return {"quat": quat.reshape(T, H, W, 4).cpu(), "trans": trans.reshape(T, H, W, 3).cpu(),
            "ok": ok.reshape(T, H, W).cpu(), "gap": gap.reshape(T, H, W).cpu()}


@torch.inference_mode()
def reference(model, frames_u8, query_idx, settings, rows, cols):
    """Returns the reference answer of one window on the evaluation grid, and its scene size."""
    out, tracks, _ = common.forward(model, frames_u8, query_idx, torch.device("cuda"), bf16=False)
    se3 = fit_per_pixel_se3_float64(tracks, out["rigidity_emb"][0].float(), query_idx, settings["num_ref_pts"],
                                    settings["se3_temp"])
    full = {"tracks": tracks.cpu(), "visibility": out["visibility_logits"][0].float().cpu(),
            "se3_quat": se3["quat"], "se3_trans": se3["trans"], "se3_ok": se3["ok"]}
    return common.sample(full, rows, cols), common.extent(full["tracks"][query_idx])


def save(path, **arrays):
    """Writes an .npz file through a partial file, so that a stopped run leaves no truncated answer to resume from."""
    partial = path.with_name(path.name + ".part")
    with open(partial, "wb") as file:
        np.savez(file, **arrays)
    partial.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=common.HelpFormatter)
    parser.add_argument("--ckpt", default="ckpt",
                        help="folder holding model.safetensors + config.json, or a Hugging Face repo id")
    parser.add_argument("--profile", default="quick", choices=common.PROFILES, help="profile of clips.json")
    parser.add_argument("--out", type=Path, default=Path("results/reference"),
                        help="folder of the references; this profile's go to OUT/<version>/<profile>/")
    parser.add_argument("--resume", action="store_true",
                        help="complete an existing reference, keeping the clips already written")
    parser.add_argument("--reverse", action="store_true", help="stream clips last to first (for a second process)")
    args = parser.parse_args()
    torch.backends.cudnn.allow_tf32 = False          # true float32: PyTorch lets cuDNN convolutions use TF32
    torch.backends.cuda.matmul.allow_tf32 = False
    config = common.load_config(args.profile)
    settings, stride = config["settings"], config["settings"]["eval_stride"]
    out_dir = args.out / config["version"] / args.profile
    if out_dir.exists() and not args.resume:
        raise SystemExit(f"{out_dir} exists: add --resume to complete it, or remove it to build it again")
    out_dir.mkdir(parents=True, exist_ok=True)
    model = common.load_model(args.ckpt, torch.device("cuda"))

    for entry in config["offline"]:
        path = out_dir / f"offline_{entry['id']}.npz"
        if path.exists():
            continue
        frames, indices = common.offline_frames(entry, settings)
        rows, cols = common.grid(frames.shape[1], frames.shape[2], stride)
        answer, scene_size = reference(model, frames, entry["query_idx"], settings, rows, cols)
        save(path, **answer, extent=scene_size, frame_indices=indices, rows=rows.numpy(), cols=cols.numpy())
        print(f"offline {entry['id']}: {frames.shape[0]} frames {tuple(frames.shape[1:3])}, scene size "
              f"{scene_size:.3f}", flush=True)

    for entry in config["stream"][::-1] if args.reverse else config["stream"]:
        path = out_dir / f"stream_{entry['id']}.npz"
        if path.exists():
            continue
        frames, indices = common.stream_frames(entry, settings)
        rows, cols = common.grid(frames.shape[1], frames.shape[2], stride)
        window, steps = entry["window"], entry["steps"]
        answers, sizes = [], []
        for step in range(1, steps + 1):             # step k: frames k .. k + window - 1, the newest is the query
            answer, scene_size = reference(model, frames[step:step + window], window - 1, settings, rows, cols)
            answers.append(answer)
            sizes.append(scene_size)
        stacked = {key: np.stack([answer[key] for answer in answers]) for key in answers[0]}
        save(path, **stacked, extent=np.array(sizes), frame_indices=indices, rows=rows.numpy(), cols=cols.numpy())
        print(f"stream {entry['id']}: window {window}, {steps} steps", flush=True)

    expected = ([f"offline_{entry['id']}.npz" for entry in config["offline"]]
                + [f"stream_{entry['id']}.npz" for entry in config["stream"]])
    missing = [name for name in expected if not (out_dir / name).exists()]
    if missing:
        print(f"{len(missing)} clips still missing (another process may be writing them): no manifest yet")
        return
    manifest = {"config": config, "files": {name: common.sha256(out_dir / name) for name in expected},
                "environment": common.environment(common.process_ids()), "ckpt": Path(args.ckpt).name}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
