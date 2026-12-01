"""Which outputs of each transformer block stay unchanged when a stream window moves on by one frame.

Windows A (frames 0..W-1) and B (frames 1..W) of a stream clip share W - 1 frames. Both run through the network under
bf16 autocast, as inference.py, the newest frame being each window's query, and every block after the image encoder
(the decoder layers, the tracking blocks beside them and the blocks of every head's decoder) has its output on the
shared frames compared, A's against B's. A block whose output for a frame did not change could be skipped for that
frame in the next window exactly.

Per block: the share of elements that are bit-identical as stored and after rounding to bf16 (what the next layer's
matrix products read), and the share of tokens and of whole frames whose elements are all identical after rounding.

    python benchmarks/reuse.py --ckpt ckpt

Writes OUT/result.json and prints, per group of blocks, the elements unchanged after rounding and the blocks with
unchanged tokens.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import torch

import common


def transformer_blocks(model):
    """Lists every transformer block after the image encoder as (group, index, block): the decoder layers, the
    tracking blocks indexed by the decoder layer they run beside, and the blocks of every head's decoder."""
    base = model.base
    blocks = [("decoder", i, block) for i, block in enumerate(base.decoder)]
    blocks += [("tracking", model.track_start_layer + i, block) for i, block in enumerate(model.tracking_blocks)]
    heads = (("camera_head", base.camera_decoder), ("point_head", base.point_decoder),
             ("confidence_head", base.conf_decoder), ("tracking_head", model.track_decoder),
             ("rigidity_head", model.rigid_decoder))
    for group, decoder in heads:
        blocks += [(group, i, block) for i, block in enumerate(decoder.blocks)]
    return blocks


def per_frame(output, frames):
    """Views a block's output, one sequence per frame [frames, tokens, width] or all frames in one sequence
    [1, frames x tokens, width], as [frames, tokens, width]."""
    return output.reshape(frames, -1, output.shape[-1])


def run_with_hooks(model, blocks, make_hook, frames, query, device):
    """Runs the network on `frames` with the forward hook make_hook(group, index) on every block."""
    handles = [block.register_forward_hook(make_hook(group, index)) for group, index, block in blocks]
    try:
        common.forward(model, frames, query, device)
    finally:
        for handle in handles:
            handle.remove()


def unchanged(a, b):
    """Shares, in percent, of a block's outputs [frames, tokens, width] that two windows give alike: elements equal as
    stored and after rounding to bf16, and tokens and frames whose elements are all equal after rounding."""
    same_bf16 = a.to(torch.bfloat16) == b.to(torch.bfloat16)
    return {"dtype": str(a.dtype), "same_elements_pct": 100 * (a == b).float().mean().item(),
            "same_bf16_pct": 100 * same_bf16.float().mean().item(),
            "same_tokens_pct": 100 * same_bf16.all(dim=-1).float().mean().item(),
            "same_frames_pct": 100 * same_bf16.flatten(1).all(dim=-1).float().mean().item()}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=common.HelpFormatter)
    parser.add_argument("--ckpt", default="ckpt",
                        help="folder holding model.safetensors + config.json, or a Hugging Face repo id")
    parser.add_argument("--profile", default="full", choices=common.PROFILES, help="profile holding the stream clip")
    parser.add_argument("--clip", default="spin", help="stream clip of the profile")
    parser.add_argument("--window", type=int, default=32, help="frames of the window")
    parser.add_argument("--out", type=Path, default=Path("results/reuse"), help="output folder")
    args = parser.parse_args()
    device = torch.device("cuda")
    config = common.load_config(args.profile)
    settings = config["settings"]
    entry = common.stream_entry(config, args.clip)
    frames = common.stream_frames(entry, settings)[0]
    window, query = args.window, args.window - 1
    if frames.shape[0] < window + 1:
        raise SystemExit(f"the clip has {frames.shape[0]} frames, fewer than two windows of {window} need")
    model = common.load_model(args.ckpt, device)
    blocks = transformer_blocks(model)
    first_window, rows = {}, []

    def record(group, index):
        def hook(module, inputs, output):
            # window A's frames 1..W-1 are window B's frames 0..W-2
            first_window[group, index] = per_frame(output, window)[1:].clone()
        return hook

    def compare(group, index):
        def hook(module, inputs, output):
            rows.append({"group": group, "index": index,
                         **unchanged(first_window.pop((group, index)), per_frame(output, window)[:-1])})
        return hook

    run_with_hooks(model, blocks, record, frames[:window], query, device)
    run_with_hooks(model, blocks, compare, frames[1:window + 1], query, device)

    H, W = frames.shape[1:3]
    print(f"{args.clip}: windows of frames 0..{window - 1} and 1..{window}, {W}x{H}, the {window - 1} shared frames "
          f"compared block by block")
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    for group, group_rows in groups.items():
        shares = " ".join(f"{row['same_bf16_pct']:.0f}" for row in group_rows)
        with_tokens = [row["index"] for row in group_rows if row["same_tokens_pct"] > 0]
        print(f"{group}, from index {group_rows[0]['index']}: elements unchanged after bf16 rounding (%) {shares}")
        print(f"  blocks with unchanged tokens: {with_tokens or 'none'}", flush=True)
    result = {"profile": args.profile, "clip": args.clip, "window": window, "size": [H, W],
              "shared_frames": window - 1, "blocks": rows}
    common.write_json(args.out / "result.json", result)
    print(f"wrote {args.out / 'result.json'}")


if __name__ == "__main__":
    main()
