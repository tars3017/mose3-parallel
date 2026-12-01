"""Checks that MoSE3 with its frames split across GPUs gives the one-GPU outputs up to floating-point rounding.

The split reorders the same computation (attention over the keys of each GPU merged by log-sum-exp, matrix products
on each GPU's rows), so its outputs cannot be bit-identical to one GPU's; they must differ no more than one-GPU runs
that change only the rounding. Two cases, both on the spin clip:

    stream   the stream engine as inference_parallel.py --stream runs it: a 32-frame window, then one new frame
             (encoder tokens handed between GPUs, outputs copied to host memory); the second window is compared
    offline  a 40-frame clip, query frame 0, through run_split_clip

Rank 0 compares the split with the one-GPU run and with one-GPU runs that are exact by construction: the frames in
reverse and in shuffled order, attention across frames with the split's Triton kernel, every linear layer run on two
halves of its rows (each GPU runs its matrix products on its own share of the tokens), and the last two together. A
split that ignores the other GPUs' keys must differ far more: it shows that the check would catch a broken split.

Per comparison: largest track difference (share of the scene size), visibility agreement, agreement of the SE(3)
fit's validity, and the 99th percentile of the rotation difference, also over the well-posed fits only (Horn top-gap
ratio above WELL_POSED in a float64 fit of the one-GPU outputs).

    torchrun --standalone --nproc_per_node 2 benchmarks/parity.py --ckpt ckpt
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import common
from fit import WELL_POSED
from reference import fit_per_pixel_se3_float64
from mose3.parallel import FrameSplit, SplitStream, gather_on_first_gpu, run_split_clip
from mose3.parallel import frames as frames_module
from mose3.parallel.attention import attention_with_logsumexp

CLIP = "spin"             # the clip of the "full" profile both cases are cut from
SHUFFLE_SEED = 0


def one_gpu(model, frames_u8, query, settings):
    out, tracks, _ = common.forward(model, frames_u8, query, torch.device("cuda"))
    rigidity = out["rigidity_emb"][0].float()
    se3 = common.attention_fit(tracks, rigidity, query, settings["num_ref_pts"], settings["se3_temp"])
    outputs = {"tracks": tracks, "visibility": out["visibility_logits"][0].float(), "se3_quat": se3["quat"],
               "se3_trans": se3["trans"], "se3_ok": se3["ok"]}
    return outputs, (tracks, rigidity)


def reordered(model, frames_u8, query, settings, order):
    """One GPU on the frames in `order` (frame 0 stays first: same first camera), outputs back in clip order."""
    outputs, _ = one_gpu(model, frames_u8[order], int((order == query).nonzero()), settings)
    back = torch.argsort(order).cuda()
    return {key: value[back] for key, value in outputs.items()}


def offline_split(model, frames_u8, query, settings):
    """The clip through run_split_clip; its outputs on rank 0, None elsewhere."""
    split = FrameSplit.even(frames_u8.shape[0])
    images = frames_u8[split.frames.start:split.frames.stop].cuda().permute(0, 3, 1, 2).float() / 255.0
    outputs = run_split_clip(model, images, query, split, settings["num_ref_pts"], settings["se3_temp"])
    return gather_on_first_gpu(outputs, split)


def stream_split(model, frames_u8, query, settings):
    """The stream engine on frames_u8[:-1], then frames_u8[-1] pushed; the outputs of the second window on rank 0
    (moved back to the GPU for the comparisons), None elsewhere."""
    engine = SplitStream(model, host_outputs=True, num_reference_points=settings["num_ref_pts"],
                         temperature=settings["se3_temp"])
    engine.start(frames_u8[:-1])
    outputs = engine.push(frames_u8[-1])
    if outputs is None:
        return None
    return {key: outputs[key].cuda() for key in common.OUTPUT_KEYS}


def triton_attention(q, k, v, half_dtypes):
    """Attention with the split's Triton kernel on one GPU (half precision), as the ring computes each GPU's part."""
    if q.dtype in half_dtypes:
        return attention_with_logsumexp(q, k, v)[0]
    return F.scaled_dot_product_attention(q, k, v)


def linear_on_half_rows(self, x):
    """nn.Linear.forward on the first and the second half of the rows separately (a different row count can make the
    matrix library pick another algorithm, as on each GPU of a split)."""
    rows = x.reshape(-1, x.shape[-1])
    if rows.shape[0] < 2:
        return F.linear(x, self.weight, self.bias)
    half = rows.shape[0] // 2
    out = torch.cat([F.linear(rows[:half], self.weight, self.bias), F.linear(rows[half:], self.weight, self.bias)])
    return out.reshape(*x.shape[:-1], out.shape[-1])


def local_keys_only(q, k, v, half_dtypes):
    return F.scaled_dot_product_attention(q, k, v)


def compare(a, b, query, gap):
    frames = [t for t in range(a["tracks"].shape[0]) if t != query]
    scene = common.extent(a["tracks"][query].cpu())
    track = ((a["tracks"][frames] - b["tracks"][frames]).norm(dim=-1) / scene).nan_to_num(nan=float("inf")).max()
    visibility = ((a["visibility"][frames] > 0) == (b["visibility"][frames] > 0)).float().mean()
    both = a["se3_ok"][frames] & b["se3_ok"][frames]
    rotation = common.rotation_degrees(a["se3_quat"][frames][both], b["se3_quat"][frames][both]).cpu().numpy()
    well_posed = gap[frames].to(both.device)[both].cpu().numpy() > WELL_POSED
    return {"track_max_diff": float(track),
            "visibility_agree_pct": 100 * float(visibility),
            "fit_ok_agree_pct": 100 * float((a["se3_ok"][frames] == b["se3_ok"][frames]).float().mean()),
            "rot_p99_diff_deg": float(np.percentile(rotation, 99)),
            "well_posed_pct": 100 * float(well_posed.mean()),
            "rot_p99_diff_well_posed_deg": float(np.percentile(rotation[well_posed], 99)),
            "rot_max_diff_well_posed_deg": float(rotation[well_posed].max())}


def one_gpu_runs(model, frames_u8, query, settings, reference):
    """The one-GPU runs that differ from the reference only in rounding."""
    T = frames_u8.shape[0]
    reverse = torch.tensor([0] + list(range(T - 1, 0, -1)))
    generator = torch.Generator().manual_seed(SHUFFLE_SEED)
    shuffle = torch.cat([torch.tensor([0]), 1 + torch.randperm(T - 1, generator=generator)])
    runs = {"one GPU": reference,
            "frames reversed": reordered(model, frames_u8, query, settings, reverse),
            "frames shuffled": reordered(model, frames_u8, query, settings, shuffle)}
    layers = model.cross_frame_attention_layers()
    linear_forward = torch.nn.Linear.forward
    try:
        for layer in layers:
            layer.attend = triton_attention
        runs["Triton attention"] = one_gpu(model, frames_u8, query, settings)[0]
        torch.nn.Linear.forward = linear_on_half_rows
        runs["Triton attention, rows in halves"] = one_gpu(model, frames_u8, query, settings)[0]
        for layer in layers:
            del layer.attend
        runs["rows in halves"] = one_gpu(model, frames_u8, query, settings)[0]
    finally:
        torch.nn.Linear.forward = linear_forward
        for layer in layers:
            layer.__dict__.pop("attend", None)
    return runs


def check_case(model, split_function, split_frames, frames_u8, query, settings, rank):
    """Compares split_function on split_frames with one-GPU runs on frames_u8 (the frames its outputs cover)."""
    split = split_function(model, split_frames, query, settings)
    # the same split with every GPU attending over its own frames only: the check must catch it
    over_all_gpus = frames_module._attention_over_all_gpus
    frames_module._attention_over_all_gpus = local_keys_only
    try:
        broken = split_function(model, split_frames, query, settings)
    finally:
        frames_module._attention_over_all_gpus = over_all_gpus
    if rank != 0:
        return None
    reference, (tracks, rigidity) = one_gpu(model, frames_u8, query, settings)
    gap = fit_per_pixel_se3_float64(tracks, rigidity, query, settings["num_ref_pts"], settings["se3_temp"])["gap"]
    runs = one_gpu_runs(model, frames_u8, query, settings, reference)
    names = list(runs)
    one_gpu_pairs = {f"{names[j]} vs {names[i]}": compare(runs[names[i]], runs[names[j]], query, gap)
                     for i in range(len(names)) for j in range(i + 1, len(names))}
    split_pairs = {f"split vs {name}": compare(run, split, query, gap) for name, run in runs.items()}
    return {"frames": frames_u8.shape[0], "query": query, "one_gpu_pairs": one_gpu_pairs, "split_pairs": split_pairs,
            "broken_split": compare(reference, broken, query, gap)}


def spread(pairs, key):
    values = [metrics[key] for metrics in pairs.values()]
    return min(values), max(values)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=common.HelpFormatter)
    parser.add_argument("--ckpt", default="ckpt",
                        help="folder holding model.safetensors + config.json, or a Hugging Face repo id")
    parser.add_argument("--out", type=Path, default=Path("results/parity"), help="output folder")
    args = parser.parse_args()
    report = common.join_process_group()
    rank, gpus = dist.get_rank(), common.world_size()

    config = common.load_config("full")
    settings = config["settings"]
    model = common.load_model(args.ckpt, torch.device("cuda", torch.cuda.current_device()))
    stream_entry = common.stream_entry(config, CLIP)
    offline_entry = next(e for e in config["offline"] if e["id"] == CLIP)
    window = stream_entry["window"]
    stream_frames = common.stream_frames(stream_entry, settings)[0][:window + 1]
    offline_frames = common.offline_frames(offline_entry, settings)[0]
    cases = {"stream": (stream_split, stream_frames, stream_frames[1:], window - 1),
             "offline": (offline_split, offline_frames, offline_frames, offline_entry["query_idx"])}

    results = {"gpus": gpus, "cases": {}}
    for name, (split_function, split_frames, frames_u8, query) in cases.items():
        case = check_case(model, split_function, split_frames, frames_u8, query, settings, rank)
        dist.barrier()
        if not report:
            continue
        results["cases"][name] = case
        for key in ("rot_p99_diff_deg", "rot_p99_diff_well_posed_deg"):
            low, high = spread(case["one_gpu_pairs"], key)
            split_low, split_high = spread(case["split_pairs"], key)
            print(f"{name} ({case['frames']} frames, {gpus} GPUs), {key}: split vs one-GPU runs "
                  f"{split_low:.3f}-{split_high:.3f} deg; one-GPU runs among themselves {low:.3f}-{high:.3f} deg; "
                  f"broken split {case['broken_split'][key]:.1f} deg", flush=True)
    if report:
        path = args.out / f"parity-{gpus}gpus.json"
        common.write_json(path, results)
        print(f"wrote {path}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
