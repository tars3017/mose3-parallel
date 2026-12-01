"""Speed and accuracy of the obvious shortcut for a stream: keep the window's computed state and recompute the whole
window only every k new frames, against recomputing every window (k = 1, the exact method).

A refresh runs MoSE3 on the whole window, as inference.py does, and keeps two things: in every layer of the trunk
(pi3's decoder and the tracking branch beside it) that attends across frames, the keys and values of the window's
frames; and every frame's trunk output and per-frame head outputs (camera pose, and the ray directions and confidence
the focal length is fitted to). A cached step sends the new frame alone through the encoder, the trunk and the
per-frame heads: in each layer that attends across frames, its keys and values replace the oldest frame's and its
queries attend over the whole window. The older frames are not recomputed, so they keep the features of the windows
they were computed in. The tracking head (the newest frame being the query) and the per-pixel SE(3) fit run on the
whole window after every new frame; the k-th, 2k-th, ... new frame is a refresh instead of a cached step.

The network runs eagerly under bf16 autocast, as the released code runs it, and the fit is the attention fit
(mose3.parallel.se3), as compiled_fit in methods.py uses it. For every k, one stream clip is timed and scored as
run.py scores a stream (`run.run_stream`: the first window and common.UNTIMED_PUSHES new frames untimed, then the
first window again and every new frame timed one by one; accuracy of every window against the reference answers of
reference.py), so the numbers compare with run.py's.

    python benchmarks/cache.py --ckpt ckpt

Needs the profile's reference answers (python benchmarks/reference.py --ckpt ckpt --profile full). Writes
OUT/result.json, one entry per k, and prints one line per k.
"""

import argparse
import contextlib
import time
from pathlib import Path

import torch

import common
from mose3.models.layers.attention import FlashAttentionRopeTracking
from mose3.parallel.stream import to_images
from run import load_reference, run_stream

# A layer of the tracking branch attends over two runs of frames: the tracking tokens of every frame, then the
# geometry tokens of every frame.
TRACKING_KEY_RUNS = 2


def forward_with_kept_frames(model, images, kept=None):
    """Runs MoSE3 on a window whose older frames' per-frame outputs were kept from earlier calls.

    The newest frames, `images` [n, 3, H, W] in [0, 1], go through the encoder, the trunk and the per-frame heads;
    the tracking head then runs on the kept frames followed by them, the newest frame being the query. This is the one
    place that uses MoSE3's private steps (mose3/models/mose3.py): it splits `MoSE3.forward_encoded` before the
    tracking head, which sees the whole window.

    Args:
        kept: the per-frame outputs of the window's older frames, oldest first, as an earlier call returned them
            without the oldest frame; None when `images` holds the whole window.

    Returns:
        For the window's frames: tracks_local [frames, H, W, 3] in each frame's camera, visibility logits
        [frames, H, W] and camera poses [frames, 4, 4]; the query frame's rigidity embedding [1, H, W, D]; and the
        window's per-frame outputs, to keep for the next call.
    """
    n, _, H, W = images.shape
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tokens = model.encode(images)
        geometry, tracking, positions, _ = model._decode(tokens, n, H, W, None)
        camera_poses, _, confidence, ray_xy = model._geometry_heads(geometry, positions, n, H, W)
        rigidity = model._rigidity_head(tracking, positions, n, H, W, frames=[n - 1])
        new = {"tracking": tracking, "camera_poses": camera_poses[0], "ray_xy": ray_xy[0],
               "confidence": confidence[0]}
        frames = new if kept is None else {key: torch.cat([kept[key], new[key]]) for key in new}
        window = frames["tracking"].shape[0]
        is_query = torch.zeros(window, dtype=torch.long, device=images.device)
        is_query[-1] = 1
        tracks_local, visibility, _, _ = model._tracking_head(
            frames["tracking"], positions[:1].expand(window, -1, -1), window, H, W, is_query,
            frames["ray_xy"][None], frames["confidence"][None])
    return tracks_local[0].float(), visibility[0].float(), frames["camera_poses"].float(), rigidity[0].float(), frames


def slide(window, newest, runs):
    """Drops the oldest frame from each of the `runs` runs of frames of keys or values `window` [1, heads,
    runs * frames * tokens, head size] and appends the newest frame's, `newest` [1, heads, runs * tokens, head size]."""
    window, newest = window.unflatten(2, (runs, -1)), newest.unflatten(2, (runs, -1))
    return torch.cat([window[:, :, :, newest.shape[3]:], newest], dim=3).flatten(2, 3)


class CachedAttention:
    """The attention of one layer that attends across frames, keeping the window's keys and values.

    Installed as the layer's `attend` (the hook of mose3.models.layers.attention). On the whole window it attends as
    the model does and keeps the keys and values. With `sliding` set, the call holds the newest frame alone: its keys
    and values replace the oldest frame's, and its queries attend over the whole window.
    """

    def __init__(self, layer):
        self.layer = layer
        self.attend = type(layer).attend                    # the model's own attention
        self.runs = TRACKING_KEY_RUNS if isinstance(layer, FlashAttentionRopeTracking) else 1
        self.keys = self.values = None
        self.sliding = False

    def __call__(self, q, k, v, half_dtypes):
        if self.sliding:
            k, v = slide(self.keys, k, self.runs), slide(self.values, v, self.runs)
        self.keys, self.values = k, v
        return self.attend(q, k, v, half_dtypes)


class CachedWindow:
    """A stream method (the interface of methods.py) on one GPU that recomputes the whole window at every
    `refresh_every`-th new frame and runs a cached step for the others; with `refresh_every` = 1 every window is
    recomputed exactly.

    `refreshed_steps` lists the new frames, counted from 1 after `stream_start`, at which the window was recomputed.
    """

    def __init__(self, model, settings, refresh_every):
        if settings["se3_sigma_px"]:
            raise ValueError("the attention fit has no pixel-distance weight: se3_sigma_px must be 0")
        self.model = model
        self.settings = settings
        self.refresh_every = refresh_every
        self.device = next(model.parameters()).device
        # The tracking head attends over the whole window after every new frame, so only the trunk's layers keep keys.
        head = {block.attn for block in model.track_decoder.blocks}
        self.attentions = [CachedAttention(layer) for layer in model.cross_frame_attention_layers()
                           if layer not in head]

    @torch.inference_mode()
    def stream_start(self, frames_u8):
        self.images = to_images(frames_u8, self.device)
        self.new_frames, self.refreshed_steps = 0, []
        return self._run(self.images, kept=None)

    @torch.inference_mode()
    def stream_step(self, frame_u8):
        image = to_images(frame_u8[None], self.device)
        self.images = torch.cat([self.images[1:], image])
        self.new_frames += 1
        if self.new_frames % self.refresh_every == 0:
            self.refreshed_steps.append(self.new_frames)
            return self._run(self.images, kept=None)
        return self._run(image, kept={key: value[1:] for key, value in self.per_frame.items()})

    @contextlib.contextmanager
    def _keys_kept(self, sliding):
        """Routes the trunk's layers that attend across frames through their CachedAttention for one model call."""
        for attention in self.attentions:
            attention.sliding = sliding
            attention.layer.attend = attention
        try:
            yield
        finally:
            for attention in self.attentions:
                del attention.layer.attend

    def _run(self, images, kept):
        """Runs the model on `images` (the whole window when `kept` is None, else the newest frame) and the SE(3) fit
        on the window; returns the window's outputs in host memory."""
        with self._keys_kept(sliding=kept is not None):
            tracks_local, visibility, camera_poses, rigidity, self.per_frame = forward_with_kept_frames(
                self.model, images, kept)
        tracks, _ = common.to_first_camera_frame(tracks_local, camera_poses)
        host = common.to_pinned({"tracks": tracks, "visibility": visibility})
        window = tracks.shape[0]
        # The fit reads the rigidity embedding of the query frame only.
        se3 = common.to_pinned(common.attention_fit(tracks, rigidity.expand(window, -1, -1, -1), window - 1,
                                                    self.settings["num_ref_pts"], self.settings["se3_temp"]))
        torch.cuda.current_stream().synchronize()
        return {**host, "se3_quat": se3["quat"], "se3_trans": se3["trans"], "se3_ok": se3["ok"]}


def summary(result):
    lines = [f"cached window | stream clip {result['clip']} of profile {result['profile']} (window {result['window']}, "
             f"{result['steps']} new frames) | {result['environment']['gpu']}",
             f"{'refresh every':>13}{'refreshes':>10}{'frames/s':>9}{'p50 s':>8}{'track err p50':>14}"
             f"{'rot err p99 (mean/worst)':>26}{'vis agree':>10}"]
    for run in result["runs"]:
        mean = run["accuracy_mean"]
        worst = max(step["rot_err_deg_p99"] for step in run["accuracy_per_step"])
        lines.append(f"{run['refresh_every']:>13}{run['refreshes']:>10}{run['mean_fps']:>9.2f}"
                     f"{run['latency_p50_s']:>8.3f}{mean['track_err_p50']:>14.2e}{mean['rot_err_deg_p99']:>17.2f}/"
                     f"{worst:<8.2f}{mean['vis_agree_pct']:>9.2f}%")
    lines.append("refresh every 1 = every window recomputed (exact); errors against the reference, mean and worst over "
                 "the new frames")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=common.HelpFormatter)
    parser.add_argument("--ckpt", default="ckpt",
                        help="folder holding model.safetensors + config.json, or a Hugging Face repo id")
    parser.add_argument("--profile", default="full", choices=common.PROFILES, help="profile holding the stream clip")
    parser.add_argument("--clip", default="spin", help="stream clip of the profile")
    parser.add_argument("--refresh-every", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32],
                        help="new frames between recomputations of the whole window; 1 recomputes every window")
    parser.add_argument("--ref", type=Path, default=Path("results/reference"),
                        help="reference answers (reference.py); holds <version>/<profile>/")
    parser.add_argument("--out", type=Path, default=Path("results/cache"), help="output folder")
    args = parser.parse_args()
    if min(args.refresh_every) < 1:
        raise SystemExit("--refresh-every takes intervals of at least one new frame")
    config = common.load_config(args.profile)
    entry = common.stream_entry(config, args.clip)
    ref_dir = load_reference(args.ref, config)
    environment = common.environment(common.process_ids())
    if environment.get("other_gpu_processes"):
        print(f"WARNING: other processes on the GPUs, timings are not valid: {environment['other_gpu_processes']}")

    start = time.perf_counter()
    model = common.load_model(args.ckpt, torch.device("cuda"))
    result = {"benchmark": config["version"], "profile": args.profile, "clip": args.clip, "window": entry["window"],
              "steps": entry["steps"], "untimed_pushes": common.UNTIMED_PUSHES, "setup_s": time.perf_counter() - start,
              "environment": environment, "runs": []}
    one_clip = {**config, "stream": [entry]}
    for refresh_every in args.refresh_every:
        method = CachedWindow(model, config["settings"], refresh_every)
        torch.cuda.reset_peak_memory_stats()
        print(f"refresh every {refresh_every} new frames:", flush=True)
        stream = run_stream(method, one_clip, ref_dir, report=True, samples=None)["clips"][args.clip]
        result["runs"].append({"refresh_every": refresh_every, "refreshes": len(method.refreshed_steps),
                               "refreshed_steps": method.refreshed_steps, **stream,
                               "peak_gpu_memory_gb": torch.cuda.max_memory_allocated() / common.GB})
    path = args.out / "result.json"
    common.write_json(path, result)
    print(f"\n{summary(result)}\nwrote {path}")


if __name__ == "__main__":
    main()
