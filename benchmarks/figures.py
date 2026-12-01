"""Draws the benchmark charts (PDF and PNG) and tables (LaTeX) from the results the other scripts write. Needs
matplotlib, not a GPU. A chart or table whose results are missing is skipped.

    breakdown         the released code per clip: network and SE(3) fit seconds       results/breakdown/
    partition         SE(3) fit per GPU against GPU count, pixel and frame partition  results/partition/
    exchange          exposed exchange cost against frames per GPU                     results/exchange/
    speedup_per_clip  ours on the most GPUs over the released code, every clip        results/run/broad/
    window_scaling    stream speedup over one GPU against window length               results/scaling/
    length            offline seconds per frame against clip length                    results/length/
    ablation          offline time and stream frame rate, from released to ours       results/run/full/
    fit_scaling       the fit's speedup against reference pixels and query pixels     results/fit_scaling/
    suite.tex         per method: offline total, speedups, stream frame rate          results/run/full/
    fit.tex           the fit alone per window: time, kernels, error vs float64       results/fit/
    fit_steps.tex     the fit built up in steps                                       results/fit_steps/
    other_models.tex  pi3 and VGGT split across GPUs: speedup and parity              results/other_models/
    schemes.tex       ring, no exchange, all-gather and Ulysses per window            results/exchange/

    python benchmarks/figures.py

"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

COLUMN_WIDTH = 3.33         # inches: one column of a two-column paper
HEIGHT = {"breakdown": 1.7, "partition": 1.9, "exchange": 1.8, "speedup_per_clip": 2.6, "window_scaling": 2.0,
          "length": 2.0, "ablation": 1.8, "fit_scaling": 1.8}       # inches, fitted to each chart's content
PNG_DPI = 200
FONT, SMALL_FONT = 7, 6
LINE, THIN, HAIRLINE = 1.2, 0.8, 0.5            # widths of data lines, guides, and axes and grid
MARKER, CROSS = 3.5, 5                          # marker sizes: data points, and lengths that ran out of memory
BAR = 0.8                                       # bar width as a share of the spacing
LADDER_BAR = 0.6
CAPSIZE = 2
LOG_MARGIN = 1.5            # room left of the first and right of the last point on a logarithmic axis
MS_PER_S = 1e3
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
# The palette's categorical colours in a fixed order; marker and line style repeat each identity in grayscale.
BLUE, ORANGE, AQUA, YELLOW, PINK = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
GPU_STYLE = {1: (BLUE, "o", "-"), 2: (ORANGE, "s", "--"), 4: (AQUA, "^", "-."), 8: (YELLOW, "D", ":")}
OURS_STYLE = {1: (ORANGE, "s", "--"), 2: (AQUA, "^", "-."), 4: (YELLOW, "D", ":"), 8: (PINK, "v", "-")}
OTHER_STYLE = (MUTED, "x", "-")                 # GPU counts without a style of their own
RELEASED = ("released", 1)
# From the released code to ours, one step at a time: (method, GPUs, label).
LADDER = (("released", 1, "released"), ("compiled", 1, "+ compiled\nnetwork"),
          ("compiled_fit", 1, "+ fit as\nattention"), ("ours", 1, "+ kernels,\nstream state"),
          ("ours", 2, "+ second\nGPU"))

plt.rcParams.update({"font.size": FONT, "axes.labelsize": FONT, "axes.titlesize": FONT, "xtick.labelsize": SMALL_FONT,
                     "ytick.labelsize": SMALL_FONT, "legend.fontsize": SMALL_FONT, "axes.edgecolor": MUTED,
                     "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT,
                     "axes.linewidth": HAIRLINE, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})


class HelpFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
    """Shows the docstring as written and every option's default."""


def save(figure, out, name):
    figure.tight_layout()
    figure.savefig(out / f"{name}.pdf")
    figure.savefig(out / f"{name}.png", dpi=PNG_DPI)
    plt.close(figure)


def grid(axis, which="y"):
    axis.grid(axis=which, color=GRID, linewidth=HAIRLINE)
    axis.set_axisbelow(True)


def ticks_at(axis_part, values, labels):
    """Ticks a logarithmic axis (axis.xaxis or axis.yaxis) at `values` only."""
    axis_part.set_ticks(values, labels)
    axis_part.set_minor_formatter(NullFormatter())


def plain_log_labels(axis_part):
    """Ticks a logarithmic axis at 1, 2 and 5 times the powers of ten, labelled as plain numbers."""
    axis_part.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    axis_part.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axis_part.set_minor_formatter(NullFormatter())


def thousands(value):
    return f"{value / 1000:.0f}k"


def geometric_mean(values):
    return float(np.exp(np.mean(np.log(values))))


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else None


def breakdown(results, out):
    data = read_json(results / "breakdown" / "result.json")
    if not data:
        return
    clips = data["clips"]
    order = sorted(clips, key=lambda clip: clips[clip]["network_s"] + clips[clip]["fit_s"])
    network = np.array([clips[clip]["network_s"] for clip in order])
    fit = np.array([clips[clip]["fit_s"] for clip in order])
    share = np.median(fit / (network + fit)) * 100
    frame_counts = sorted({clips[clip]["frames"] for clip in order})
    frames = str(frame_counts[0]) if len(frame_counts) == 1 else f"{frame_counts[0]}-{frame_counts[-1]}"
    figure, axis = plt.subplots(figsize=(COLUMN_WIDTH, HEIGHT["breakdown"]))
    positions = np.arange(len(order))
    axis.bar(positions, network, width=BAR, color=BLUE, linewidth=0, label="network")
    axis.bar(positions, fit, width=BAR, bottom=network, color=ORANGE, linewidth=0, label="per-pixel SE(3) fit",
             edgecolor="white")
    axis.set_xticks([])
    axis.set_xlabel(f"{len(order)} clips of {frames} frames, sorted")
    axis.set_ylabel("released code (s)")
    axis.legend(frameon=False, loc="upper left")
    axis.text(len(order) - 1, (network + fit).max(), f"fit: median {share:.1f}% of a clip", ha="right", va="bottom",
              fontsize=SMALL_FONT)
    grid(axis)
    save(figure, out, "breakdown")


def partition(results, out):
    data = read_json(results / "partition" / "result.json")
    if not data or not data["clips"]:
        return
    rows = next(iter(data["clips"].values()))["by_gpus"]          # the first clip measured
    gpus = np.array([row["gpus"] for row in rows])
    pixel = np.array([row["pixel_partition_s"] for row in rows]) * MS_PER_S
    frame = np.array([row["frame_partition_s"] for row in rows]) * MS_PER_S
    figure, axis = plt.subplots(figsize=(COLUMN_WIDTH, HEIGHT["partition"]))
    axis.plot(gpus, pixel[0] * gpus[0] / gpus, color=MUTED, linewidth=THIN, linestyle=":", label="ideal 1/P")
    axis.plot(gpus, pixel, color=BLUE, marker="o", markersize=MARKER, linewidth=LINE, label="pixel partition (ours)")
    axis.plot(gpus, frame, color=ORANGE, marker="s", markersize=MARKER, linewidth=LINE, linestyle="--",
              label="frame partition")
    axis.set_xscale("log", base=2)
    axis.set_yscale("log", base=2)
    axis.set_xticks(gpus, [str(int(g)) for g in gpus])
    powers = 2.0 ** np.arange(np.floor(np.log2(pixel.min())), np.ceil(np.log2(frame.max())) + 1)
    ticks_at(axis.yaxis, powers, [f"{power:g}" for power in powers])
    axis.set_xlabel("GPUs")
    axis.set_ylabel("SE(3) fit per GPU (ms)")
    axis.legend(frameon=False)
    grid(axis, "both")
    save(figure, out, "partition")


def exchange(results, out):
    data = read_json(results / "exchange" / "result.json")
    if not data or not data["points"]:
        return
    points = sorted(data["points"], key=lambda point: point["frames_per_gpu"])
    frames = np.array([point["frames_per_gpu"] for point in points])
    cost = np.array([point["exposed_pct"] for point in points])
    interval = np.array([point["interval_pct"] for point in points])
    bound = data["hiding_bound_frames"]
    figure, axis = plt.subplots(figsize=(COLUMN_WIDTH, HEIGHT["exchange"]))
    axis.axvspan(bound, frames.max() * LOG_MARGIN, color=GRID, linewidth=0)
    axis.axvline(bound, color=MUTED, linewidth=THIN, linestyle="--")
    axis.set_title(f"shaded: hidden by the model, from F/(B s) = {bound:.1f} frames per GPU", loc="left",
                   fontsize=SMALL_FONT)
    axis.axhline(0, color=MUTED, linewidth=HAIRLINE)
    axis.errorbar(frames, cost, yerr=interval, color=BLUE, marker="o", markersize=MARKER, linewidth=LINE,
                  capsize=CAPSIZE, label="measured (95% interval)")
    axis.set_xscale("log", base=2)
    ticks_at(axis.xaxis, frames, [f"{f:g}" for f in frames])
    axis.set_xlim(frames.min() / LOG_MARGIN, frames.max() * LOG_MARGIN)
    axis.set_xlabel("frames per GPU")
    axis.set_ylabel("exposed exchange (% of a step)")
    axis.legend(frameon=False, loc="upper right")
    grid(axis)
    save(figure, out, "exchange")


def window_scaling(results, out):
    """Draws the stream speedup over one GPU against the window length. The dotted lines are the scaling model: P
    GPUs share the one-GPU time t1 per frame, and a serial time per frame does not shrink, so the speedup is
    P / (1 + P serial / t1). The serial time of P GPUs is read off the measurements: the median over the windows of
    tP - t1 / P."""
    times = {}
    for path in sorted((results / "scaling").glob("w*-g*.json")):
        run = json.loads(path.read_text())
        times[(run["window"], run["gpus"])] = run["median_s_per_frame"]
    windows = sorted({window for window, gpus in times if gpus == 1})
    if not windows:
        return
    figure, axis = plt.subplots(figsize=(COLUMN_WIDTH, HEIGHT["window_scaling"]))
    one_gpu = np.array([times[(window, 1)] for window in windows])
    for gpus in sorted({gpus for _, gpus in times if gpus > 1}):
        measured = [(window, times[(window, 1)] / times[(window, gpus)]) for window in windows
                    if (window, gpus) in times]
        if not measured:
            continue
        color, marker, style = GPU_STYLE.get(gpus, OTHER_STYLE)
        serial = float(np.median([times[(window, gpus)] - times[(window, 1)] / gpus for window, _ in measured]))
        axis.plot(windows, gpus / (1 + gpus * serial / one_gpu), color=color, linewidth=THIN, linestyle=":")
        axis.plot(*zip(*measured), color=color, marker=marker, linestyle=style, markersize=MARKER, linewidth=LINE,
                  label=f"{gpus} GPUs (serial {serial * MS_PER_S:.0f} ms)")
    axis.set_xscale("log", base=2)
    axis.set_xticks(windows, [str(window) for window in windows])
    axis.set_xlabel("window (frames)")
    axis.set_ylabel("speedup over one GPU")
    axis.legend(frameon=False, title="dotted: scaling model", title_fontsize=SMALL_FONT)
    grid(axis)
    save(figure, out, "window_scaling")


def length(results, out):
    records = [json.loads(path.read_text()) for path in sorted((results / "length").glob("*.json"))]
    if not records:
        return
    series = [("released", BLUE, "o", "-", lambda record: record["method"] == "released")]
    for gpus in sorted({record["gpus"] for record in records if record["method"] == "ours"}):
        series.append((f"ours, {gpus} GPU{'s' if gpus > 1 else ''}", *OURS_STYLE.get(gpus, OTHER_STYLE),
                       lambda record, g=gpus: record["method"] == "ours" and record["gpus"] == g))
    figure, axis = plt.subplots(figsize=(COLUMN_WIDTH, HEIGHT["length"]))
    for label, color, marker, style, selects in series:
        mine = sorted((record for record in records if selects(record)), key=lambda record: record["frames"])
        done = [record for record in mine if "median_s" in record]
        if not done:
            continue
        axis.plot([r["frames"] for r in done], [r["median_s"] / r["frames"] for r in done], color=color,
                  marker=marker, linestyle=style, linewidth=LINE, markersize=MARKER, label=label)
        for record in mine:
            if record.get("out_of_memory"):       # drawn at the height of the longest clip that fitted
                axis.plot(record["frames"], done[-1]["median_s"] / done[-1]["frames"], color=color, marker="x",
                          markersize=CROSS, linestyle="none")
    axis.set_xscale("log", base=2)
    axis.set_yscale("log")
    lengths = sorted({record["frames"] for record in records})
    ticks_at(axis.xaxis, lengths, [str(frames) for frames in lengths])
    plain_log_labels(axis.yaxis)
    axis.set_xlabel("clip length (frames)")
    axis.set_ylabel("seconds per frame")
    axis.legend(frameon=False)
    grid(axis, "both")
    save(figure, out, "length")


def load_runs(results, profile):
    """Returns run.py's results of a profile by (method, GPUs)."""
    runs = {}
    for path in sorted((results / "run" / profile).glob("*/result.json")):
        run = json.loads(path.read_text())
        runs[(run["method"], run["gpus"])] = run
    return runs


def ladder(runs):
    """Returns the steps from the released code to ours that have both offline and stream results, as (key, label)."""
    steps = [((method, gpus), label) for method, gpus, label in LADDER]
    steps += [(("ours", gpus), f"+ {gpus} GPUs") for method, gpus in sorted(runs)
              if method == "ours" and gpus > LADDER[-1][1]]
    return [(key, label) for key, label in steps
            if key in runs and runs[key].get("offline") and runs[key].get("stream")]


def offline_speedups(runs, key):
    base, other = runs[RELEASED]["offline"]["clips"], runs[key]["offline"]["clips"]
    return {clip: base[clip]["median_s"] / other[clip]["median_s"] for clip in other if clip in base}


def stream_speedups(runs, key):
    base, other = runs[RELEASED]["stream"]["clips"], runs[key]["stream"]["clips"]
    return {clip: other[clip]["mean_fps"] / base[clip]["mean_fps"] for clip in other if clip in base}


def speedup_per_clip(runs, out):
    """Ours on the most GPUs over the released code on every clip of a profile, sorted, with the geometric mean: one
    panel per mode (offline, stream) both runs have."""
    ours = [key for key in runs if key[0] == "ours"]
    if RELEASED not in runs or not ours:
        return
    fastest = max(ours, key=lambda key: key[1])
    panels = []
    for mode, speedups in (("offline", offline_speedups), ("stream", stream_speedups)):
        if runs[RELEASED].get(mode) and runs[fastest].get(mode):
            panels.append((mode, speedups(runs, fastest)))
    if not panels:
        return
    height = HEIGHT["speedup_per_clip"] * len(panels) / 2
    figure, axes = plt.subplots(len(panels), 1, figsize=(COLUMN_WIDTH, height), squeeze=False)
    for axis, (mode, speedups) in zip(axes[:, 0], panels):
        values = np.sort(np.array(list(speedups.values())))
        mean = geometric_mean(values)
        axis.bar(np.arange(len(values)), values, width=BAR, color=BLUE, linewidth=0)
        axis.axhline(mean, color=TEXT, linewidth=THIN, linestyle="--")
        axis.set_title(f"dashed: geometric mean {mean:.2f}x", loc="left", fontsize=SMALL_FONT)
        axis.set_xticks([])
        axis.set_xlabel(f"{mode} clips ({len(values)}), sorted")
        axis.set_ylabel("speedup over released")
        grid(axis)
    save(figure, out, "speedup_per_clip")


def ablation(runs, steps, out):
    figure, (left, right) = plt.subplots(1, 2, figsize=(COLUMN_WIDTH * 2, HEIGHT["ablation"]))
    positions = np.arange(len(steps))
    offline = [runs[key]["offline"]["total_s"] for key, _ in steps]
    stream = [geometric_mean([clip["mean_fps"] for clip in runs[key]["stream"]["clips"].values()]) for key, _ in steps]
    for axis, values, label, form in [(left, offline, "offline, all clips (s)", "{:.1f}"),
                                      (right, stream, "stream (frames/s)", "{:.2f}")]:
        axis.bar(positions, values, width=LADDER_BAR, color=BLUE, linewidth=0)
        for position, value in zip(positions, values):
            axis.text(position, value, form.format(value), ha="center", va="bottom", fontsize=SMALL_FONT)
        axis.set_xticks(positions, [step_label for _, step_label in steps])
        axis.set_ylabel(label)
        grid(axis)
    save(figure, out, "ablation")


def write_table(out, name, header, rows):
    """Writes a LaTeX tabular: the first column left-aligned, the others right-aligned."""
    columns = "l" + "r" * (len(header) - 1)
    lines = [f"\\begin{{tabular}}{{{columns}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule",
             *(" & ".join(row) + " \\\\" for row in rows), "\\bottomrule", "\\end{tabular}"]
    (out / f"{name}.tex").write_text("\n".join(lines) + "\n")


def times(value):
    return f"{value:.2f}$\\times$"


def suite_table(runs, steps, out):
    rows = []
    for key, label in steps:
        run = runs[key]
        offline_mean = geometric_mean(list(offline_speedups(runs, key).values()))
        stream_mean = geometric_mean(list(stream_speedups(runs, key).values()))
        fps = geometric_mean([clip["mean_fps"] for clip in run["stream"]["clips"].values()])
        rows.append([label.replace("\n", " "), f"{run['offline']['total_s']:.1f}", times(offline_mean), f"{fps:.2f}",
                     times(stream_mean)])
    write_table(out, "suite", ["method", "offline (s)", "speedup", "stream (frames/s)", "speedup"], rows)


def fit_table(results, out):
    """The fit alone per window length: time, kernels and pixels off by more than 0.1 degree, released vs ours."""
    data = read_json(results / "fit" / "result.json")
    if not data:
        return
    rows = []
    for window in sorted(data["windows"], key=int):
        released, ours = data["windows"][window]["released"], data["windows"][window]["ours"]
        rows.append([window, f"{released['seconds'] * MS_PER_S:.0f}", f"{ours['seconds'] * MS_PER_S:.1f}",
                     times(released["seconds"] / ours["seconds"]), f"{released['kernels']:,}", f"{ours['kernels']}",
                     f"{released['errors']['all']['pixels_over_0.1_deg']:,}",
                     f"{ours['errors']['all']['pixels_over_0.1_deg']:,}"])
    write_table(out, "fit", ["window", "released (ms)", "ours (ms)", "speedup", "kernels", "kernels",
                             "px > 0.1 deg", "px > 0.1 deg"], rows)


def fit_steps_table(results, out):
    """The fit built up step by step: time, speedup over the released fit, kernels, pixels off by more than 0.1 deg."""
    data = read_json(results / "fit_steps" / "result.json")
    if not data:
        return
    rows = [[name, f"{step['seconds'] * MS_PER_S:.1f}", times(step["speedup"]), f"{step['kernels']:,}",
             f"{step['errors']['all']['pixels_over_0.1_deg']:,}"] for name, step in data["steps"].items()]
    write_table(out, "fit_steps", ["step", "time (ms)", "speedup", "kernels", "px > 0.1 deg"], rows)


def other_models_table(results, out):
    """Each model split across GPUs: speedup over one GPU, and the split's 99th-percentile relative difference of the
    3D points next to that of one GPU on reordered frames (rounding only)."""
    rows = []
    for path in sorted((results / "other_models").glob("*-g*.json")):
        data = json.loads(path.read_text())
        for count in data["frame_counts"]:
            rows.append([data["model"], str(count["frames"]), times(count["speedup"]),
                         f"{count['split_vs_one_gpu']['points_rel_diff']['p99']:.1e}",
                         f"{count['reordered_vs_one_gpu']['points_rel_diff']['p99']:.1e}"])
    if rows:
        write_table(out, "other_models", ["model", "frames", "speedup", "split p99", "reordered p99"], rows)


def schemes_table(results, out):
    """Time per stream frame of each way to attend across GPUs, and its difference to the ring (95% interval)."""
    data = read_json(results / "exchange" / "result.json")
    if not data:
        return
    rows = []
    for window in sorted(data["windows"], key=int):
        result = data["windows"][window]
        for scheme, mean_ms in result["mean_ms"].items():
            difference = "" if scheme == "ring" else "{:+.1f}% $\\pm$ {:.1f}".format(*result["vs_ring_pct"][scheme])
            rows.append([f"{window} ({result['frames_per_gpu']:g} per GPU)", scheme, f"{mean_ms:.1f}", difference])
    write_table(out, "schemes", ["window (frames)", "attention across GPUs", "ms per frame", "vs ring"], rows)


def fit_scaling(results, out):
    """The fit's speedup over the released fit against the number of reference pixels and against the pixels fitted."""
    data = read_json(results / "fit_scaling" / "result.json")
    if not data:
        return
    figure, (left, right) = plt.subplots(1, 2, figsize=(COLUMN_WIDTH * 2, HEIGHT["fit_scaling"]))
    references = [row["references"] for row in data["references"]]
    left.plot(references, [row["speedup"] for row in data["references"]], color=BLUE, marker="o",
              markersize=MARKER, linewidth=LINE)
    left.set_xscale("log")
    ticks_at(left.xaxis, references, [thousands(count) for count in references])
    left.set_xlabel("reference pixels")
    pixels = [row["size"][0] * row["size"][1] for row in data["strides"]]
    right.plot(pixels, [row["speedup"] for row in data["strides"]], color=BLUE, marker="o", markersize=MARKER,
               linewidth=LINE)
    right.set_xscale("log")
    ticks_at(right.xaxis, pixels, [thousands(count) for count in pixels])
    right.set_xlabel("query pixels")
    for axis in (left, right):
        axis.set_ylabel("speedup over released fit")
        axis.set_ylim(bottom=0)
        grid(axis)
    save(figure, out, "fit_scaling")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=HelpFormatter)
    parser.add_argument("--results", type=Path, default=Path("results"), help="folder the other scripts write to")
    parser.add_argument("--suite-profile", default="full",
                        help="profile whose run.py results give the ablation and the suite table (every method)")
    parser.add_argument("--clips-profile", default="broad",
                        help="profile whose run.py results give the per-clip speedup (released and ours)")
    parser.add_argument("--out", type=Path, default=Path("results/figures"), help="output folder")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    breakdown(args.results, args.out)
    partition(args.results, args.out)
    exchange(args.results, args.out)
    window_scaling(args.results, args.out)
    fit_scaling(args.results, args.out)
    fit_table(args.results, args.out)
    fit_steps_table(args.results, args.out)
    other_models_table(args.results, args.out)
    schemes_table(args.results, args.out)
    length(args.results, args.out)
    speedup_per_clip(load_runs(args.results, args.clips_profile), args.out)
    runs = load_runs(args.results, args.suite_profile)
    steps = ladder(runs)
    if len(steps) > 1 and steps[0][0] == RELEASED:        # every speedup is over the released code
        ablation(runs, steps, args.out)
        suite_table(runs, steps, args.out)
    print(f"wrote {sorted(path.name for path in args.out.iterdir())}")


if __name__ == "__main__":
    main()
