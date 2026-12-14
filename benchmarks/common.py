"""Shared pieces of the benchmark: the suite (clips.json), the network step, the SE(3) fits, timing, and accuracy
against the reference answers.

The scripts run from the repository root (`python benchmarks/<script>.py`, or under torchrun) with the package
installed (`pip install -e .`). Video paths in clips.json are relative to the repository root.

A method's outputs are CPU tensors at full resolution, in the coordinates of the first frame's camera (as inference.py
writes them): tracks [T, H, W, 3], visibility [T, H, W] logits, se3_quat [T, H, W, 4] (w x y z), se3_trans
[T, H, W, 3] and se3_ok [T, H, W]. Accuracy is measured on the evaluation grid: every `eval_stride`-th pixel of
every `eval_stride`-th row.
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import triton

from mose3.models.mose3 import MoSE3
from mose3.parallel import init_distributed, se3
from mose3.parallel.se3 import ReferencePool, fit_pixel_rows
from mose3.utils.video_io import load_video_clip

REPO = Path(__file__).resolve().parent.parent
CONFIG_PATH = Path(__file__).with_name("clips.json")
PROFILES = tuple(json.loads(CONFIG_PATH.read_text())["profiles"])
OUTPUT_KEYS = ("tracks", "visibility", "se3_quat", "se3_trans", "se3_ok")
REFERENCE_SEED = 0          # the released fit samples its reference pixels with this seed
EMBEDDING_EPS = 1e-6        # the released fit normalizes the rigidity embeddings with this epsilon
GB = 1e9
DIVISION_GUARD = 1e-30      # keeps a ratio finite when its denominator is zero
HASH_BLOCK = 1 << 24        # bytes read at a time when hashing a file
NVIDIA_SMI_TIMEOUT_S = 30
UNTIMED_PUSHES = 2          # new stream frames left out of a frame rate: the first calls of a shape may still compile


class HelpFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
    """Shows a script's docstring as written and every option's default."""


def load_config(profile):
    """Returns the settings and one profile of clips.json as one dict."""
    config = json.loads(CONFIG_PATH.read_text())
    return {"version": config["version"], "profile": profile, "settings": config["settings"],
            **config["profiles"][profile]}


def load_settings():
    """Returns the settings of clips.json, which every profile shares."""
    return json.loads(CONFIG_PATH.read_text())["settings"]


def load_frames(video, settings, num_frames, start_frame=0, frame_interval=0):
    """Loads frames of a video as uint8 [T, H, W, 3] on the CPU, sized by the suite's settings.

    Args:
        video: path relative to the repository root, or absolute.
        frame_interval: stride between the frames; 0 spreads `num_frames` evenly from `start_frame` to the end.

    Returns:
        The frames and their indices in the video.
    """
    frames_u8, indices, _ = load_video_clip(REPO / video, num_frames=num_frames, start_frame=start_frame,
                                            frame_interval=frame_interval, max_w=settings["max_w"],
                                            max_h=settings["max_h"], central_crop=settings["central_crop"])
    return torch.from_numpy(np.ascontiguousarray(frames_u8)), [int(i) for i in indices]


def stream_entry(config, clip):
    """Returns the stream clip `clip` of a profile (load_config), or stops with a message if it has none."""
    entry = next((e for e in config["stream"] if e["id"] == clip), None)
    if entry is None:
        raise SystemExit(f"no stream clip {clip} in profile {config['profile']}")
    return entry


def tokens_per_frame(model, H, W):
    """Returns the tokens of one H x W frame in MoSE3's decoder: its image patches and pi3's register tokens."""
    base = model.base
    return (H // base.patch_size) * (W // base.patch_size) + base.patch_start_idx


def offline_frames(entry, settings):
    """Loads the frames of an offline clip and their indices in the video."""
    return load_frames(entry["video"], settings, entry["num_frames"], entry.get("start_frame", 0),
                       entry["frame_interval"])


def stream_frames(entry, settings):
    """Loads the window + steps frames of a stream clip, `frame_interval` apart in the video (consecutive when it is
    not set), and their indices in the video."""
    return load_frames(entry["video"], settings, entry["window"] + entry["steps"], entry.get("start_frame", 0),
                       entry.get("frame_interval", 1))


def load_model(ckpt, device):
    """Loads MoSE3 from a folder or a Hugging Face repo id, in evaluation mode on `device`."""
    return MoSE3.from_pretrained(ckpt, strict=True).to(device).eval()


def to_first_camera_frame(points_local, camera_poses):
    """Re-expresses camera-to-world poses [T, 4, 4] in the first camera's frame and lifts per-frame camera points
    [T, H, W, 3] into it, as inference.py does."""
    camera_poses = torch.linalg.inv(camera_poses[0:1]) @ camera_poses
    R, t = camera_poses[:, :3, :3], camera_poses[:, :3, 3]
    points = torch.einsum("tij,thwj->thwi", R, points_local) + t[:, None, None, :]
    return points, camera_poses


def forward(model, frames_u8, query_idx, device, bf16=True):
    """Runs inference.py's network step on uint8 frames [T, H, W, 3]: the model under bf16 autocast (all in float32
    when `bf16` is False, for the reference answers), then the tracks in the first camera's coordinates.

    Returns:
        The model's outputs, the tracks [T, H, W, 3] and the camera poses [T, 4, 4].
    """
    images = (frames_u8.to(device).permute(0, 3, 1, 2).float() / 255.0).unsqueeze(0)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bf16):
        out = model(images, query_frame_idx=query_idx)
    tracks, camera_poses = to_first_camera_frame(out["tracks_local"][0].float(), out["camera_poses"][0].float())
    return out, tracks, camera_poses


def to_pinned(tensors):
    """Starts copying GPU tensors into pinned host memory and returns the host tensors; the caller synchronizes."""
    host = {}
    for key, value in tensors.items():
        host[key] = torch.empty(value.shape, dtype=value.dtype, pin_memory=True)
        host[key].copy_(value, non_blocking=True)
    return host


def reference_pixels(num_pixels, num_reference_points, device):
    """Returns the query pixels the released fit pools over: the first `num_reference_points` of a seeded random
    permutation."""
    generator = torch.Generator(device=device)
    generator.manual_seed(REFERENCE_SEED)
    return torch.randperm(num_pixels, generator=generator, device=device)[:min(num_reference_points, num_pixels)]


def query_embedding(rigidity_emb, query_idx):
    """Returns the query frame's rigidity embeddings [pixels, D] as float32 unit vectors, as the released fit does."""
    return F.normalize(rigidity_emb[query_idx].reshape(-1, rigidity_emb.shape[-1]).float(), dim=-1, eps=EMBEDDING_EPS)


def attention_fit(tracks, rigidity_emb, query_idx, num_reference_points, temperature):
    """Runs the attention fit (`mose3.parallel.se3`, the per-pixel SE(3) fit of the multi-GPU code) on one GPU, every
    query pixel in one call, with the reference pixels of the released fit.

    Returns:
        On the GPU, as `fit_per_pixel_se3` returns them: `quat` [T, H, W, 4], `trans` [T, H, W, 3], `ok` [T, H, W].
    """
    T, H, W, _ = tracks.shape
    P = H * W
    reference_index = reference_pixels(P, num_reference_points, tracks.device)
    embedding = query_embedding(rigidity_emb, query_idx)
    pool = ReferencePool(embedding, reference_index, tracks.reshape(T, P, 3)[:, reference_index].contiguous(),
                         query_idx)
    quat, trans, ok = fit_pixel_rows(embedding, pool, slice(0, P), temperature)
    return {"quat": quat.view(T, H, W, 4), "trans": trans.view(T, H, W, 3), "ok": ok.view(T, H, W)}


# How the SE(3) fit's moments kernel (mose3.parallel.se3) divides a table's columns: "release" keeps the release's
# blocks of 128 columns; "tuned" picks the block (16 to 128 columns) and the warps by timing for each number of pixels
# and columns, so that a narrow table (a GPU that fits against a few frames) does not compute mostly padding.
MOMENTS_TILES = ("release", "tuned")
TUNED_MOMENTS = triton.autotune(
    configs=[triton.Config({"BLOCK_M": block_m}, num_warps=warps, num_stages=2)
             for block_m in (16, 32, 64, 128) for warps in (4, 8)],
    key=["P", "M"])(se3._moments_kernel)
RELEASE_WEIGHTED_MOMENTS = se3.weighted_moments


def tuned_weighted_moments(query, reference, table, scale):
    """Returns what `weighted_moments` (mose3.parallel.se3) returns, its moments computed by TUNED_MOMENTS."""
    P, D = query.shape
    K, M = table.shape
    row_max = torch.empty(P, device=query.device, dtype=torch.float32)
    se3._row_max_kernel[(triton.cdiv(P, 64),)](query, reference, row_max, P, K, scale, D=D, BLOCK_P=64, BLOCK_K=64,
                                               num_warps=4)
    out = torch.empty(P, M, device=query.device, dtype=torch.float32)

    def grid(meta):
        return triton.cdiv(P, 128), triton.cdiv(M, meta["BLOCK_M"])

    TUNED_MOMENTS[grid](query, reference, table, out, row_max, P, K, M, scale, D=D, BLOCK_P=128, BLOCK_K=32,
                        GROUP=se3.REFERENCE_GROUP)
    return out


def use_moments_tile(tile):
    """Makes every SE(3) fit of mose3.parallel.se3 compute its moments with the column blocks of `tile`, one of
    MOMENTS_TILES."""
    se3.weighted_moments = RELEASE_WEIGHTED_MOMENTS if tile == "release" else tuned_weighted_moments


def grid(H, W, stride):
    """Returns the rows and columns of the evaluation grid: every stride-th, starting half a stride in."""
    return torch.arange(stride // 2, H, stride), torch.arange(stride // 2, W, stride)


def sample(output, rows, cols):
    """Picks full-resolution outputs [T, H, W, ...] on the evaluation grid, as numpy arrays [T, h, w, ...]."""
    return {key: output[key][:, rows][:, :, cols].numpy() for key in OUTPUT_KEYS}


def extent(points):
    """Returns the scene size: the diagonal of the bounding box of the finite 3D points [..., 3] (the query frame's)."""
    points = points.reshape(-1, 3)
    points = points[torch.isfinite(points).all(-1)]
    return (points.amax(0) - points.amin(0)).norm().item()


def check_output(output, T, H, W):
    """Checks that a method returned every output, on the CPU, at full resolution."""
    shapes = {"tracks": (T, H, W, 3), "visibility": (T, H, W), "se3_quat": (T, H, W, 4), "se3_trans": (T, H, W, 3),
              "se3_ok": (T, H, W)}
    for key, shape in shapes.items():
        value = output.get(key)
        if not torch.is_tensor(value):
            raise ValueError(f"output '{key}' missing")
        if value.device.type != "cpu":
            raise ValueError(f"output '{key}' must be in host memory, got {value.device}")
        if tuple(value.shape) != shape:
            raise ValueError(f"output '{key}' has shape {tuple(value.shape)}, expected {shape}")


def timed_call(function):
    """Returns the result and the wall-clock seconds of one call.

    A method returns its outputs in host memory, so its GPU work is finished when it returns; the synchronizations
    only keep work queued before or after the call out of the interval.
    """
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = function()
    torch.cuda.synchronize()
    return result, time.perf_counter() - start


def median_seconds(function, repeats):
    """Calls `function` once untimed and then `repeats` times timed; returns the median seconds and the last result."""
    function()
    seconds = []
    for _ in range(repeats):
        result, elapsed = timed_call(function)
        seconds.append(elapsed)
    return float(np.median(seconds)), result


def slowest_seconds(function):
    """Returns the seconds one call of `function` takes on the slowest GPU of the process group, all GPUs starting
    together (every GPU calls it)."""
    torch.cuda.synchronize()
    dist.barrier()
    seconds = torch.tensor([timed_call(function)[1]], device="cuda")
    dist.all_reduce(seconds, op=dist.ReduceOp.MAX)
    return seconds.item()


def kernel_count(function):
    """Counts the GPU activities (kernels, copies and fills) of one call of `function`, with the PyTorch profiler."""
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profiler:
        function()
        torch.cuda.synchronize()
    return sum(1 for event in profiler.events() if event.device_type == torch.autograd.DeviceType.CUDA)


def rotation_degrees(qa, qb):
    """Returns the angle between unit quaternions [..., 4] in degrees, as 4 asin(min(|q - q'|, |q + q'|) / 2) in
    float64 (2 acos(|<q, q'>|) cannot resolve angles below a few hundredths of a degree in float32)."""
    qa, qb = qa.double(), qb.double()
    gap = torch.minimum((qa - qb).norm(dim=-1), (qa + qb).norm(dim=-1))
    return torch.rad2deg(4 * torch.asin((gap / 2).clamp(max=1.0)))


def _quat_to_rot(q):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)


def _stats(values, prefix, quantiles=(50, 90, 99), maximum=False):
    empty = values.size == 0
    result = {f"{prefix}_p{q}": float("nan") if empty else float(np.percentile(values, q)) for q in quantiles}
    if maximum:
        result[f"{prefix}_max"] = float("nan") if empty else float(values.max())
    return result


def accuracy(pred, ref, query_idx, scene_size):
    """Scores outputs against the reference on the evaluation grid, over every frame but the query frame.

    Tracks: one global scale and translation are fitted on the points the reference sees (the paper's protocol),
    then the distance is taken as a share of the scene size; also without the alignment (raw). Visibility: agreement
    of the signs of the logits. SE(3): the rotation angle between the two fits, and the translation in the aligned
    coordinates (x' = s x + b, so t' = s t + b - R b), where both fits are valid.
    """
    T = ref["tracks"].shape[0]
    frames = [t for t in range(T) if t != query_idx]
    p = pred["tracks"][frames].reshape(-1, 3).astype(np.float64)
    r = ref["tracks"][frames].reshape(-1, 3).astype(np.float64)
    mask = (ref["visibility"][frames].reshape(-1) > 0) & np.isfinite(p).all(1)
    p_mean, r_mean = p[mask].mean(0), r[mask].mean(0)
    p_centred, r_centred = p[mask] - p_mean, r[mask] - r_mean
    scale = float((p_centred * r_centred).sum() / max((p_centred ** 2).sum(), DIVISION_GUARD))
    shift = r_mean - scale * p_mean
    aligned = np.linalg.norm(scale * p[mask] + shift - r[mask], axis=1) / scene_size
    raw = np.linalg.norm(p[mask] - r[mask], axis=1) / scene_size
    result = {"track_points": int(mask.sum()), "scale": scale}
    result.update(_stats(aligned, "track_err"))
    result.update(_stats(raw, "track_err_raw", quantiles=(50, 99)))
    result["vis_agree_pct"] = float(100 * ((pred["visibility"][frames] > 0) == (ref["visibility"][frames] > 0)).mean())

    ok_p, ok_r = pred["se3_ok"][frames].reshape(-1), ref["se3_ok"][frames].reshape(-1)
    both = ok_p & ok_r
    qp = pred["se3_quat"][frames].reshape(-1, 4)[both].astype(np.float64)
    qr = ref["se3_quat"][frames].reshape(-1, 4)[both].astype(np.float64)
    qp /= np.maximum(np.linalg.norm(qp, axis=1, keepdims=True), DIVISION_GUARD)
    qr /= np.maximum(np.linalg.norm(qr, axis=1, keepdims=True), DIVISION_GUARD)
    angle = np.degrees(2 * np.arccos(np.clip(np.abs((qp * qr).sum(1)), 0, 1)))
    tp = pred["se3_trans"][frames].reshape(-1, 3)[both].astype(np.float64)
    tr = ref["se3_trans"][frames].reshape(-1, 3)[both].astype(np.float64)
    tp = scale * tp + shift - _quat_to_rot(qp) @ shift
    trans = np.linalg.norm(tp - tr, axis=1) / scene_size
    result.update(_stats(angle, "rot_err_deg", quantiles=(50, 99), maximum=True))
    result["rot_err_over_1deg_pct"] = float(100 * (angle > 1).mean()) if angle.size else float("nan")
    result.update(_stats(trans, "trans_err", quantiles=(50, 99)))
    result["se3_ok_mismatch_pct"] = float(100 * (ok_p != ok_r).mean())
    return result


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(HASH_BLOCK), b""):
            digest.update(block)
    return digest.hexdigest()


def join_process_group():
    """Joins the process group when launched with torchrun; returns whether this process reports the results (rank 0,
    or the only process)."""
    if "WORLD_SIZE" not in os.environ:
        return True
    init_distributed()
    return dist.get_rank() == 0


def world_size():
    return dist.get_world_size() if dist.is_initialized() else 1


def process_ids():
    """Returns the process ids of every rank; a collective under torchrun, so every rank calls it."""
    if not dist.is_initialized():
        return [os.getpid()]
    ids = [None] * dist.get_world_size()
    dist.all_gather_object(ids, os.getpid())
    return ids


def _nvidia_smi(*arguments):
    return subprocess.run(["nvidia-smi", *arguments, "--format=csv,noheader"], capture_output=True, text=True,
                          timeout=NVIDIA_SMI_TIMEOUT_S).stdout.strip()


def environment(own_process_ids=()):
    """Records the GPU and the software of this machine, and the processes of other runs on its GPUs (timings taken
    while another process uses a GPU are not valid). `own_process_ids` are this run's processes, left out."""
    info = {"time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    own = set(own_process_ids)
    try:
        info["nvidia_smi"] = _nvidia_smi("--query-gpu=driver_version,clocks.max.sm,power.limit,utilization.gpu,"
                                         "memory.used")
        processes = _nvidia_smi("--query-compute-apps=pid,used_memory").splitlines()
        info["other_gpu_processes"] = [line for line in processes if int(line.split(",")[0]) not in own]
    except (OSError, subprocess.TimeoutExpired, ValueError):
        info["nvidia_smi"] = "unavailable"
    info.update({"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
                 "gpu": torch.cuda.get_device_name(), "gpus": world_size(), "cpus_visible": os.cpu_count()})
    try:
        with open("/proc/cpuinfo") as cpuinfo:
            info["cpu"] = next(line.split(":", 1)[1].strip() for line in cpuinfo if line.startswith("model name"))
    except (OSError, StopIteration):
        pass
    return info


def write_json(path, data):
    """Writes `data` as indented JSON at `path`, creating its folder."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1))
