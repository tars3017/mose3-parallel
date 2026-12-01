"""How much attention an exact score bound could skip: on one stream window, the share of attention tiles whose
every score lies at least delta below the largest score of its query row.

FlashAttention works through a softmax attention tile by tile, --tile queries by --tile keys. A tile can be left out
without changing the output beyond rounding when, for each of its query rows, every score in the tile is at least
delta below that row's largest score: the skipped keys then carry at most keys x e^-delta of the row's total weight,
which is below the output's rounding (2^-8 in bf16, 2^-24 in float32) once delta is large enough. Scores are
q k / sqrt(head size), as the attention forms them, and are computed here in float32 for every call of one window (the
network under bf16 autocast, as inference.py; the newest frame is the query). The share of tiles that could be skipped
is recorded per call and, weighted by each call's work, over all calls of each kind:

    across  attention across frames (MoSE3.cross_frame_attention_layers)
    within  attention within a frame in the decoder, the tracking blocks and the heads, on one frame in every
            --frame-stride (the image encoder calls its attention function directly and is not observed)

It is an upper bound: a method would have to find these tiles without computing their scores.

    python benchmarks/skippable.py --ckpt ckpt

Writes OUT/result.json and prints the skippable share of each kind's attention work.
"""

import argparse
import contextlib
import math
from pathlib import Path

import torch
import torch.nn.functional as F

import common

KINDS = {"across": "attention across frames", "within": "attention within a frame"}
QUERY_TILES_AT_ONCE = 8     # query tiles whose scores are formed together: bounds the memory of one score matrix


@contextlib.contextmanager
def observed_attention(modules, observe):
    """Calls observe(module, q, k) before every attention call of `modules` while the context lasts.

    `modules` are attention modules with an `attend` attribute (FlashAttentionRope, FlashAttentionRopeTracking); q and
    k are [sequences, heads, tokens, head size], as the module passes them to its attention. Each module gets an
    instance attribute that observes and then runs the attention it had; whatever it had is restored on exit.
    """
    previous = {module: module.__dict__.get("attend") for module in modules}

    def observing(module, attend):
        def attend_observed(q, k, v, half_dtypes):
            observe(module, q, k)
            return attend(q, k, v, half_dtypes=half_dtypes)
        return attend_observed

    try:
        for module in modules:
            module.attend = observing(module, module.attend)
        yield
    finally:
        for module, attend in previous.items():
            if attend is None:
                module.__dict__.pop("attend", None)
            else:
                module.attend = attend


def skippable_tiles(q, k, deltas, tile):
    """Counts the (query tile, key tile) pairs of one attention call whose scores all lie at least delta below their
    rows' largest score, for each delta.

    Args:
        q, k: [sequences, heads, tokens, head size], as the attention receives them.

    Returns:
        The number of skippable pairs for each delta, and the number of pairs.
    """
    scale = q.shape[-1] ** -0.5
    keys = k.shape[2]
    key_tiles = -(-keys // tile)
    rows_at_once = tile * QUERY_TILES_AT_ONCE
    skippable = dict.fromkeys(deltas, 0)
    pairs = 0
    # The call runs inside the network's bf16 autocast, which would round the scores to bf16.
    with torch.autocast(device_type="cuda", enabled=False):
        for sequence in range(q.shape[0]):
            for head in range(q.shape[1]):
                head_keys = k[sequence, head].float()
                for start in range(0, q.shape[2], rows_at_once):
                    scores = (q[sequence, head, start:start + rows_at_once].float() @ head_keys.T) * scale
                    gap = scores - scores.amax(dim=1, keepdim=True)
                    rows = gap.shape[0]
                    row_tiles = -(-rows // tile)
                    # padding with -inf leaves the largest gap of every tile unchanged
                    gap = F.pad(gap, (0, key_tiles * tile - keys, 0, row_tiles * tile - rows), value=-math.inf)
                    largest_gap = gap.view(row_tiles, tile, key_tiles, tile).amax(dim=(1, 3))
                    for delta in deltas:
                        skippable[delta] += int((largest_gap < -delta).sum())
                    pairs += largest_gap.numel()
    return skippable, pairs


def summary(calls, deltas):
    """Summarizes the calls of one kind: the skippable share of their work (sequences x heads x queries x keys), the
    calls with any skippable tile at the first delta, and the bound keys x e^-delta on the weight skipped in a row."""
    work = [call["sequences"] * call["heads"] * call["queries"] * call["keys"] for call in calls]
    most_keys = max(call["keys"] for call in calls)
    return {"calls": len(calls),
            "calls_with_skippable_tiles": sum(call["skippable_pct"][f"{deltas[0]:g}"] > 0 for call in calls),
            "skippable_work_pct": {f"{delta:g}": sum(w * call["skippable_pct"][f"{delta:g}"]
                                                     for w, call in zip(work, calls)) / sum(work)
                                   for delta in deltas},
            "skipped_weight_bound": {f"{delta:g}": most_keys * math.exp(-delta) for delta in deltas}}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=common.HelpFormatter)
    parser.add_argument("--ckpt", default="ckpt",
                        help="folder holding model.safetensors + config.json, or a Hugging Face repo id")
    parser.add_argument("--profile", default="full", choices=common.PROFILES, help="profile holding the stream clip")
    parser.add_argument("--clip", default="spin", help="stream clip of the profile")
    parser.add_argument("--window", type=int, default=32, help="frames of the window")
    parser.add_argument("--kinds", nargs="+", default=list(KINDS), choices=list(KINDS), help="attention calls scored")
    parser.add_argument("--deltas", type=float, nargs="+", default=[12.0, 17.0, 28.0],
                        help="gaps below each row's largest score, in the softmax's exponent; the first also counts "
                             "the calls with skippable tiles")
    parser.add_argument("--tile", type=int, default=128, help="queries and keys per tile")
    parser.add_argument("--frame-stride", type=int, default=4,
                        help="attention within a frame is scored on one frame in this many")
    parser.add_argument("--out", type=Path, default=Path("results/skippable"), help="output folder")
    args = parser.parse_args()
    device = torch.device("cuda")
    config = common.load_config(args.profile)
    settings = config["settings"]
    entry = common.stream_entry(config, args.clip)
    frames = common.stream_frames(entry, settings)[0][:args.window]
    if frames.shape[0] < args.window:
        raise SystemExit(f"the clip has {frames.shape[0]} frames, fewer than the window {args.window}")
    model = common.load_model(args.ckpt, device)
    across = set(model.cross_frame_attention_layers())
    names = {module: name for name, module in model.named_modules()}
    observed = [module for module in model.modules() if hasattr(module, "attend")
                and ("across" if module in across else "within") in args.kinds]
    calls = []

    def score(module, q, k):
        kind = "across" if module in across else "within"
        stride = 1 if kind == "across" else args.frame_stride
        skippable, pairs = skippable_tiles(q[::stride], k[::stride], args.deltas, args.tile)
        calls.append({"module": names[module], "kind": kind, "sequences": q.shape[0],
                      "scored_sequences": -(-q.shape[0] // stride), "heads": q.shape[1], "queries": q.shape[2],
                      "keys": k.shape[2], "skippable_pct": {f"{d:g}": 100 * skippable[d] / pairs for d in args.deltas}})

    with observed_attention(observed, score):
        common.forward(model, frames, args.window - 1, device)

    H, W = frames.shape[1:3]
    tokens_per_frame = common.tokens_per_frame(model, H, W)
    print(f"{args.clip}: window {args.window} frames {W}x{H}, {tokens_per_frame} tokens per frame, tiles of "
          f"{args.tile} x {args.tile}")
    kinds = {}
    for kind in args.kinds:
        kinds[kind] = summary([call for call in calls if call["kind"] == kind], args.deltas)
        totals = kinds[kind]
        print(f"{KINDS[kind]}: {totals['calls']} calls, {totals['calls_with_skippable_tiles']} with skippable tiles at "
              f"delta {args.deltas[0]:g}")
        for delta in args.deltas:
            key = f"{delta:g}"
            print(f"  delta {key:>4}: {totals['skippable_work_pct'][key]:5.2f}% of the work skippable (skipped weight "
                  f"at most {totals['skipped_weight_bound'][key]:.1e} of a row's)")
    result = {"profile": args.profile, "clip": args.clip, "window": args.window, "size": [H, W],
              "tokens_per_frame": tokens_per_frame, "tile": args.tile, "deltas": args.deltas,
              "frame_stride": args.frame_stride, "kinds": kinds, "calls": calls}
    common.write_json(args.out / "result.json", result)
    print(f"wrote {args.out / 'result.json'}")


if __name__ == "__main__":
    main()
