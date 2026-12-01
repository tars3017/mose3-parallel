"""How much of the exchange between GPUs the ring hides, and how the ring compares with generic sequence parallelism.

`ours` streams a window of each length in `--windows` on the GPUs it is launched with, and times each new frame with
the attention across GPUs done four ways, in alternating order with the same compiled model:

    ring        the release: keys and values travel around the GPUs while each attends over the ones it holds
    none        the ring's work without any exchange: each GPU's own keys and values stand in for the others' (wrong
                outputs; the step as it would be if the exchange were free)
    allgather   generic sequence parallelism: every GPU's keys and values gathered first, then one attention call
    ulysses     DeepSpeed-Ulysses: the attention heads divided among the GPUs, with an exchange before and after

A step's time is the slowest GPU's. The exposed exchange is ring minus none as a share of ring, with a 95% interval
over the paired rounds. The scaling model hides the exchange from F / (B s) frames per GPU: F the attention
throughput of one GPU, B the bandwidth to the next GPU, s the tokens of one frame. F and B are measured here too.

  torchrun --standalone --nproc_per_node 2 benchmarks/exchange.py --ckpt ckpt --windows 8 16 32
"""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

import common
from methods import Ours
from mose3.parallel import frames as frames_module
from mose3.parallel.attention import attention_with_logsumexp, merge_attention, ring_attention

EXTRA_FRAMES = 16             # frames after the window that the pushes cycle through
WARM_PUSHES = 3               # untimed pushes per scheme and window (the first ones compile)
THROUGHPUT_FRAMES = 8         # frames of keys in the attention whose throughput is F: near the hiding bound
BANDWIDTH_BYTES = 64 << 20    # bytes per transfer when measuring B: large enough that the transfer's latency vanishes
MEASURE_REPEATS = 20
Z_95 = 1.96


def send_and_receive(sends, receives, group=None):
    """Sends every (tensor, global rank) of `sends` and fills every (tensor, global rank) of `receives`, all at once,
    and waits for them."""
    operations = [dist.P2POp(dist.isend, tensor, peer, group) for tensor, peer in sends]
    operations += [dist.P2POp(dist.irecv, tensor, peer, group) for tensor, peer in receives]
    if operations:
        for request in dist.batch_isend_irecv(operations):
            request.wait()


def global_ranks(group):
    return [dist.get_global_rank(group, rank) for rank in range(dist.get_world_size(group))]


def no_exchange(q, k, v, group, frame_counts):
    """The ring's attention and merges with a copy of this GPU's keys and values in place of every other GPU's."""
    out, lse = attention_with_logsumexp(q, k, v)
    stand_in = torch.stack([k, v]).clone()
    size = dist.get_world_size(group)
    for step in range(1, size):
        part_out, part_lse = attention_with_logsumexp(q, stand_in[0], stand_in[1])
        out, lse = merge_attention(out, lse, part_out, part_lse, q.dtype if step + 1 == size else torch.float32)
    return out


def allgather_attention(q, k, v, group, frame_counts):
    """Generic sequence parallelism: fetches every GPU's keys and values first (nothing overlaps the transfer), then
    attends over all of them at once."""
    rank, peers = dist.get_rank(group), global_ranks(group)
    k, v = k.contiguous(), v.contiguous()
    tokens_per_frame = k.shape[2] // frame_counts[rank]
    keys, values, sends, receives = [], [], [], []
    for gpu, frames in enumerate(frame_counts):
        if gpu == rank:
            keys.append(k)
            values.append(v)
            continue
        shape = (*k.shape[:2], tokens_per_frame * frames, k.shape[3])
        keys.append(k.new_empty(shape))
        values.append(v.new_empty(shape))
        sends += [(k, peers[gpu]), (v, peers[gpu])]
        receives += [(keys[-1], peers[gpu]), (values[-1], peers[gpu])]
    send_and_receive(sends, receives, group)
    out, _ = attention_with_logsumexp(q, torch.cat(keys, dim=2), torch.cat(values, dim=2))
    return out.to(q.dtype)


def ulysses_attention(q, k, v, group, frame_counts):
    """DeepSpeed-Ulysses: each GPU attends over every GPU's tokens for its share of the attention heads. First every
    GPU sends the others their heads of its queries, keys and values; after the attention, every GPU sends the others
    the outputs for their tokens. Inputs are one sequence [1, heads, tokens, head size], as in the release."""
    rank, peers = dist.get_rank(group), global_ranks(group)
    if q.shape[1] % len(peers):
        raise ValueError(f"{q.shape[1]} attention heads cannot be divided among {len(peers)} GPUs")
    heads = q.shape[1] // len(peers)

    def heads_of(gpu):
        return slice(gpu * heads, (gpu + 1) * heads)

    def tokens_held_by(gpu, tensor):
        return tensor.shape[2] // frame_counts[rank] * frame_counts[gpu]

    # 1. Every GPU gets every GPU's tokens for its own heads.
    gathered = {"q": [], "k": [], "v": []}
    sends, receives = [], []
    for gpu in range(len(peers)):
        for name, tensor in (("q", q), ("k", k), ("v", v)):
            if gpu == rank:
                gathered[name].append(tensor[:, heads_of(rank)])
                continue
            part = tensor.new_empty((1, heads, tokens_held_by(gpu, tensor), tensor.shape[3]))
            gathered[name].append(part)
            sends.append((tensor[:, heads_of(gpu)].contiguous(), peers[gpu]))
            receives.append((part, peers[gpu]))
    send_and_receive(sends, receives, group)
    out, _ = attention_with_logsumexp(torch.cat(gathered["q"], dim=2), torch.cat(gathered["k"], dim=2),
                                      torch.cat(gathered["v"], dim=2))

    # 2. Every GPU gets back the outputs for its own tokens, one share of the heads from each GPU.
    result = torch.empty_like(q, memory_format=torch.contiguous_format)
    received, sends, receives = {}, [], []
    first_token = 0
    for gpu in range(len(peers)):
        tokens = slice(first_token, first_token + tokens_held_by(gpu, q))
        first_token = tokens.stop
        if gpu == rank:
            result[:, heads_of(rank)] = out[:, :, tokens]
            continue
        received[gpu] = q.new_empty((1, heads, q.shape[2], q.shape[3]))
        sends.append((out[:, :, tokens].contiguous(), peers[gpu]))
        receives.append((received[gpu], peers[gpu]))
    send_and_receive(sends, receives, group)
    for gpu, part in received.items():
        result[:, heads_of(gpu)] = part
    return result


SCHEMES = {"ring": ring_attention, "none": no_exchange, "allgather": allgather_attention,
           "ulysses": ulysses_attention}


def use(scheme):
    """Makes the release's attention across GPUs run `scheme`. The custom operator that calls it is opaque to the
    compiler, so every scheme runs in the same compiled graphs."""
    frames_module.ring_attention = SCHEMES[scheme]


def time_schemes(engine, frames_u8, window, schemes, rounds):
    """Seconds per new frame of each scheme, `rounds` paired rounds with the order reversed every other round."""
    def new_frame(step):
        return frames_u8[window + step % (frames_u8.shape[0] - window)]

    engine.start(frames_u8[:window])
    step = 0
    for _ in range(WARM_PUSHES):
        for scheme in schemes:
            use(scheme)
            engine.push(new_frame(step))
        step += 1
    seconds = {scheme: [] for scheme in schemes}
    for round_index in range(rounds):
        for scheme in schemes if round_index % 2 == 0 else schemes[::-1]:
            use(scheme)
            seconds[scheme].append(common.slowest_seconds(lambda: engine.push(new_frame(step))))
        step += 1
    use("ring")
    return {scheme: np.array(values) for scheme, values in seconds.items()}


def paired(base, other):
    """Mean of other - base as a share of base's mean, and its 95% interval, in percent."""
    difference = other - base
    return (100 * difference.mean() / base.mean(),
            100 * Z_95 * difference.std(ddof=1) / math.sqrt(len(difference)) / base.mean())


def attention_throughput(heads, head_dim, tokens):
    """FLOP/s of the half-precision attention kernel the ring uses, over `tokens` queries and keys."""
    q, k, v = (torch.randn(1, heads, tokens, head_dim, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    seconds, _ = common.median_seconds(lambda: attention_with_logsumexp(q, k, v), MEASURE_REPEATS)
    return 4 * tokens ** 2 * heads * head_dim / seconds


def link_bandwidth():
    """Bytes per second each GPU sends to the next while receiving from the previous one, as in a ring step."""
    rank, size = dist.get_rank(), dist.get_world_size()
    outgoing = torch.empty(BANDWIDTH_BYTES // 2, dtype=torch.bfloat16, device="cuda")
    incoming = torch.empty_like(outgoing)

    def ring_step():
        send_and_receive([(outgoing, (rank + 1) % size)], [(incoming, (rank - 1) % size)])

    ring_step()
    seconds = [common.slowest_seconds(ring_step) for _ in range(MEASURE_REPEATS)]
    return BANDWIDTH_BYTES / float(np.median(seconds))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--ckpt", default="ckpt", help="MoSE3 weights (folder or Hugging Face repository)")
    parser.add_argument("--video", default="examples/spin.mp4", help="video the windows are read from")
    parser.add_argument("--windows", type=int, nargs="+", default=[8, 16, 32], help="window lengths in frames")
    parser.add_argument("--schemes", nargs="+", default=list(SCHEMES), choices=list(SCHEMES),
                        help="ways to attend across GPUs; ring is always timed")
    parser.add_argument("--rounds", type=int, default=30, help="paired timed rounds per window")
    parser.add_argument("--out", type=Path, default=Path("results/exchange"), help="output folder")
    args = parser.parse_args()
    report = common.join_process_group()
    gpus = common.world_size()
    if gpus < 2:
        raise SystemExit("the exchange needs at least two GPUs: torchrun --standalone --nproc_per_node 2 ...")
    schemes = ["ring"] + [scheme for scheme in args.schemes if scheme != "ring"]
    settings = common.load_settings()
    method = Ours(args.ckpt, settings)
    model = method.engine.model
    attention = model.cross_frame_attention_layers()[0]
    heads, head_dim = attention.num_heads, attention.qkv.in_features // attention.num_heads

    windows = {}
    for window in args.windows:
        frames_u8 = common.load_frames(args.video, settings, window + EXTRA_FRAMES, frame_interval=1)[0]
        seconds = time_schemes(method.engine, frames_u8, window, schemes, args.rounds)
        windows[window] = {"frames_per_gpu": window / gpus, "mean_ms": {s: 1e3 * v.mean() for s, v in seconds.items()},
                           "vs_ring_pct": {s: paired(seconds["ring"], v) for s, v in seconds.items() if s != "ring"}}
        if report:
            print(f"window {window} on {gpus} GPUs: " + ", ".join(
                f"{s} {1e3 * v.mean():.1f} ms" for s, v in seconds.items()), flush=True)
    H, W = frames_u8.shape[1:3]
    tokens_per_frame = common.tokens_per_frame(model, H, W)
    throughput = attention_throughput(heads, head_dim, THROUGHPUT_FRAMES * tokens_per_frame)
    bandwidth = link_bandwidth()
    dist.destroy_process_group()
    if not report:
        return
    bound = throughput / (bandwidth * tokens_per_frame)
    points = []
    if "none" in schemes:
        for window, result in windows.items():
            # ring minus none, as a share of ring: the opposite sign of none's difference to ring
            cost, interval = result["vs_ring_pct"]["none"]
            points.append({"window": window, "frames_per_gpu": result["frames_per_gpu"], "exposed_pct": -cost,
                           "interval_pct": interval})
    result = {"gpus": gpus, "video": args.video, "tokens_per_frame": tokens_per_frame, "heads": heads,
              "head_dim": head_dim, "attention_flops": throughput, "bandwidth_bytes_per_s": bandwidth,
              "hiding_bound_frames": bound, "rounds": args.rounds, "windows": windows, "points": points,
              "environment": common.environment()}
    print(f"F = {throughput / 1e12:.0f} TFLOP/s, B = {bandwidth / 1e9:.1f} GB/s per direction, s = {tokens_per_frame} "
          f"tokens per frame: the exchange hides from {bound:.1f} frames per GPU", flush=True)
    for point in points:
        print(f"  {point['frames_per_gpu']:g} frames per GPU: exposed exchange {point['exposed_pct']:+.2f}% "
              f"(+-{point['interval_pct']:.2f}%)", flush=True)
    path = args.out / f"result-{gpus}gpus.json" if gpus > 2 else args.out / "result.json"
    common.write_json(path, result)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
