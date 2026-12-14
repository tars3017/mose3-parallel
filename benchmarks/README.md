# Benchmarks

The speed and accuracy measurements behind this repository's multi-GPU code (`mose3.parallel`,
`inference_parallel.py`): the same videos, the same timing rules and the same reference answers for every method,
from MoSE3's released code to ours on one and two GPUs. Every script writes its results as JSON under
`results/<script>/` (git-ignored) and prints a short summary; `figures.py` turns them into charts and tables.
`python benchmarks/<script>.py --help` shows each script's options and defaults.

## Setup

Install the repository as in the main README, then the package itself (the scripts import `mose3`) and matplotlib
for the charts:

```bash
pip install -e .
pip install matplotlib
```

Download the weights into `ckpt/` (`huggingface-cli download` with older versions of `huggingface_hub`):

```bash
hf download mose3-tracker/MoSE3 --local-dir ckpt
```

Fetch the DROID videos into `benchmarks/videos/` and build the reference answers of a profile into
`results/reference/` (every script runs from the repository root):

```bash
python benchmarks/fetch_droid.py
python benchmarks/reference.py --ckpt ckpt --profile broad
python benchmarks/reference.py --ckpt ckpt --profile full
```

VGGT is needed only for `other_models.py --model vggt` and is not a dependency of this repository. Install its code
without its dependencies, so that the installed PyTorch and NumPy stay as they are, and the one package it adds. Its
weights (`facebook/VGGT-1B`, CC BY-NC 4.0, non-commercial) download from Hugging Face on first use:

```bash
pip install --no-deps git+https://github.com/facebookresearch/vggt
pip install einops
```

## The suite

`clips.json` holds the settings shared by every clip (resolution, SE(3) fit settings, evaluation grid) and three
profiles. The videos are the three examples of this repository (`examples/`) and episodes of the DROID robot
dataset, each the first exterior camera's recording, unmodified.

| profile | offline | stream | used for |
|---|---|---|---|
| quick | 6 clips of 16 frames | 2 clips: 16-frame window, 8 new frames | a quick check |
| full | 6 clips of 40 frames (butterfly 30) | 2 clips: 32-frame window, 32 new frames | every method: speed, ablation, one vs two GPUs |
| broad | the 6 full clips and 20 DROID episodes of 40 frames from 13 labs | none | the speedup on many scenes (released vs ours) |

Timing a few clips is enough for the speeds (they vary little from clip to clip); the broad profile shows that the
speedup holds across scenes, offline only, where a clip costs seconds. The broad profile's DROID episodes were picked
by a fixed rule, without looking at their content (see `fetch_droid.py`). Do not edit `clips.json`: `run.py` checks
it against the one the reference was built with.

## Methods

`methods.py` holds four methods, each adding one step to the one before:

| method | network | SE(3) fit | GPUs |
|---|---|---|---|
| `released` | `inference.py` (bf16 autocast) | released (`mose3.utils.per_point_se3`) | 1 |
| `compiled` | the encoder, decoder and tracking blocks compiled with `torch.compile` (max-autotune, as `ours`) | released | 1 |
| `compiled_fit` | compiled | the attention fit (`mose3.parallel.se3`) | 1 |
| `ours` | `mose3.parallel`: bf16 weights, fused MLP kernels, compiled with max-autotune, frames split across GPUs; a stream keeps each frame's encoder tokens | the release's, divided by pixels | 1 or more, under torchrun |

## What is measured

| | |
|---|---|
| offline | seconds to process one clip: model, per-pixel SE(3) fit, results in CPU memory (no video decoding, no file writing); the median of the profile's `repeats` calls after `warmup` untimed ones |
| stream | a live video: the first `window` frames once, then one new frame at a time; after each, the results for the last `window` frames with the newest frame as the query, every window recomputed exactly. Score: new frames over their total time (frames/s), after the first window and two new frames untimed |
| accuracy | against the model computed in high precision (network in float32, SE(3) fit in float64), on every 8th pixel of every 8th row |
| track err | 3D distance to the reference over the scene size (the diagonal of the query frame's points), after one global scale and shift (the paper's protocol) |
| rot err | angle between the per-pixel rotations, in degrees, where both fits are valid |
| p50 / p99 | median / the value 99 % of the points stay below |
| peak memory | `torch.cuda.max_memory_allocated` |

Rules: nothing else runs on the GPUs (`run.py` warns when another process is there); speeds are compared only on
the same GPU model; a method is as accurate as the released code if its errors against the reference are no larger.
The compiled methods compile again for every new shape, and with max-autotune the second call of a shape still
compiles, so they are timed with `--warmup 3`.

## Claims and how to reproduce them

| claim | command | output | figure / table |
|---|---|---|---|
| the DROID videos are the published episodes | `python benchmarks/fetch_droid.py` | `benchmarks/videos/` | |
| the reference answers are the model in high precision | `python benchmarks/reference.py --ckpt ckpt --profile broad` | `results/reference/v3/<profile>/` | |
| two GPUs give the one-GPU outputs up to floating-point rounding | `torchrun --standalone --nproc_per_node 2 benchmarks/parity.py --ckpt ckpt` | `results/parity/parity-2gpus.json` | |
| the released SE(3) fit takes a large share of every clip (median 48.6 %) | `python benchmarks/breakdown.py --ckpt ckpt` | `results/breakdown/result.json` | `breakdown` |
| the fit as an attention is faster than the released fit, runs far fewer kernels and is at least as close to a float64 fit | `python benchmarks/fit.py --ckpt ckpt` | `results/fit/result.json` | `fit.tex` |
| each step of the fit as an attention adds speed: one matrix product for the moments, Horn solved in registers, softmax and moments in one kernel | `python benchmarks/fit_steps.py --ckpt ckpt` | `results/fit_steps/result.json` | `fit_steps.tex` |
| the fit's speedup across reference counts (up to every pixel) and image resolutions | `python benchmarks/fit_scaling.py --ckpt ckpt` | `results/fit_scaling/result.json` | `fit_scaling` |
| dividing the fit by pixels keeps scaling with the GPU count, dividing it by frames falls behind (2.7 times slower at 16 partitions) | `python benchmarks/partition.py --ckpt ckpt --moments-tile tuned` | `results/partition/result.json` | `partition` |
| what dividing the fit by image rows instead of by the transformer's frames gains on a whole clip, with the same outputs | `torchrun --standalone --nproc_per_node 2 benchmarks/repartition.py --ckpt ckpt --windows 16 --offline --compile-mode default --moments-tile tuned` (and `--nproc_per_node` 1, 4, 8) | `results/repartition/result-2gpus-offline.json` | text |
| ours is faster than the released code on other GPU models too, on one 64-frame clip | `python benchmarks/length.py --ckpt ckpt --method released --video examples/spin.mp4 --lengths 64 --repeats 3`, then ours under torchrun (below) | `results/length/<method>-<GPUs>gpu-64.json` | text |
| the ring hides the exchange between GPUs from F / (B s) frames per GPU (F, B measured), and is faster than all-gather everywhere; Ulysses is never more than 1.4 % faster than it, except at 2 frames per GPU on four GPUs (13 %) | `torchrun --standalone --nproc_per_node 2 benchmarks/exchange.py --ckpt ckpt` | `results/exchange/result.json` | `exchange`, `schemes.tex` |
| the same runtime splits pi3 and VGGT-1B across two GPUs, as close to one GPU as one GPU on reordered frames | `torchrun --standalone --nproc_per_node 2 benchmarks/other_models.py --ckpt ckpt --model pi3` (and `--model vggt`) | `results/other_models/<model>-g2.json` | `other_models.tex` |
| the network's attention and matrix products already run near the GPU's dense bf16 peak, eager and compiled (pass `--peak-tflops` on a GPU other than the L40) | `python benchmarks/throughput.py --ckpt ckpt` | `results/throughput/result.json` | text |
| an exact bound on the attention scores could skip only a small share of the attention tiles | `python benchmarks/skippable.py --ckpt ckpt` | `results/skippable/result.json` | text |
| between consecutive stream windows almost nothing past the first decoder layer is unchanged, so no exact reuse is left | `python benchmarks/reuse.py --ckpt ckpt` | `results/reuse/result.json` | text |
| caching the window's state and recomputing it only every k frames is faster but its rotation error grows quickly with k | `python benchmarks/cache.py --ckpt ckpt` | `results/cache/result.json` | text |
| ours is faster than the released code, at its accuracy: every method on the full profile, and the released code vs ours on two GPUs on the broad profile | `python benchmarks/run.py --ckpt ckpt --profile full --method released --save-samples`, then the other methods (below) | `results/run/<profile>/<method>-<GPUs>gpu/` | `speedup_per_clip`, `ablation`, `suite.tex` |
| ours on two GPUs gives ours on one GPU on every clip | `python benchmarks/compare.py results/run/full/ours-1gpu results/run/full/ours-2gpu` | `results/compare/full/ours-2gpu_vs_ours-1gpu.json` | |
| the stream speedup over one GPU grows with the window | `torchrun --standalone --nproc_per_node 2 benchmarks/scaling.py --ckpt ckpt --window 32` (and `--nproc_per_node 1`) | `results/scaling/w32-g2.json` | `window_scaling` |
| offline time per frame against clip length, and the longest clip that fits | `python benchmarks/length.py --ckpt ckpt --method released --lengths 128` | `results/length/released-1gpu-128.json` | `length` |
| every chart and the table | `python benchmarks/figures.py` | `results/figures/` | all |

## Reproducing every number

The commands below, in this order, reproduce every result on one machine with two GPUs; each writes under
`results/`. Most of their time goes to compiling. Videos and reference answers come first (Setup).

Every method on the full profile (the compiled methods get three untimed calls per clip), and the runs compared:

```bash
python benchmarks/run.py --ckpt ckpt --profile full --save-samples --method released
python benchmarks/run.py --ckpt ckpt --profile full --save-samples --method compiled --warmup 3
python benchmarks/run.py --ckpt ckpt --profile full --save-samples --method compiled_fit --warmup 3
torchrun --standalone --nproc_per_node 1 \
    benchmarks/run.py --ckpt ckpt --profile full --save-samples --method ours --warmup 3
torchrun --standalone --nproc_per_node 2 \
    benchmarks/run.py --ckpt ckpt --profile full --save-samples --method ours --warmup 3
python benchmarks/compare.py results/run/full/ours-1gpu results/run/full/ours-2gpu
torchrun --standalone --nproc_per_node 2 benchmarks/parity.py --ckpt ckpt
```

The released code and ours on two GPUs on the broad profile's 26 clips, and compared clip by clip:

```bash
python benchmarks/run.py --ckpt ckpt --profile broad --modes offline --save-samples --method released
torchrun --standalone --nproc_per_node 2 \
    benchmarks/run.py --ckpt ckpt --profile broad --modes offline --save-samples --method ours --warmup 3
python benchmarks/compare.py results/run/broad/released-1gpu results/run/broad/ours-2gpu
```

The per-pixel SE(3) fit:

```bash
python benchmarks/breakdown.py --ckpt ckpt
python benchmarks/fit.py --ckpt ckpt
python benchmarks/fit_steps.py --ckpt ckpt
python benchmarks/fit_scaling.py --ckpt ckpt
python benchmarks/partition.py --ckpt ckpt --moments-tile tuned
```

The exchange between the GPUs, and the other models split by the same runtime (VGGT installed as in Setup):

```bash
torchrun --standalone --nproc_per_node 2 benchmarks/exchange.py --ckpt ckpt
torchrun --standalone --nproc_per_node 2 benchmarks/other_models.py --ckpt ckpt --model pi3
torchrun --standalone --nproc_per_node 2 benchmarks/other_models.py --model vggt
```

Why one GPU has no exact shortcut left, and what the obvious approximate one costs:

```bash
python benchmarks/throughput.py --ckpt ckpt
python benchmarks/skippable.py --ckpt ckpt
python benchmarks/reuse.py --ckpt ckpt
python benchmarks/cache.py --ckpt ckpt
```

Stream speed against the window length, on one and two GPUs (repeat for `--window` 8, 16, 32 and 64):

```bash
torchrun --standalone --nproc_per_node 1 benchmarks/scaling.py --ckpt ckpt --window 32
torchrun --standalone --nproc_per_node 2 benchmarks/scaling.py --ckpt ckpt --window 32
```

On four GPUs (one machine with four; repeat `scaling.py` for `--window` 64), the parity check, the stream speed and
the exchange:

```bash
torchrun --standalone --nproc_per_node 4 benchmarks/parity.py --ckpt ckpt
torchrun --standalone --nproc_per_node 4 benchmarks/scaling.py --ckpt ckpt --window 32
torchrun --standalone --nproc_per_node 4 benchmarks/exchange.py --ckpt ckpt
```

The fit divided by image rows or by frames, on one 16-frame clip offline, on one GPU and more (repeat the second
command with `--nproc_per_node` 4 and 8; on one GPU the two partitions are the same computation). Both partitions run
the fit's moments kernel with column blocks tuned for each table's size (`--moments-tile tuned`), so that the frame
partition's narrow tables are not computed mostly as padding. `--compile-mode default` compiles `ours` with
inductor's default mode, in minutes instead of the tens of minutes of max-autotune, so the same commands are quick on
other GPUs too; each result records its modes, and only results of the same modes are compared:

```bash
nvidia-smi topo -m
torchrun --standalone --nproc_per_node 1 \
    benchmarks/repartition.py --ckpt ckpt --windows 16 --offline --compile-mode default --moments-tile tuned
torchrun --standalone --nproc_per_node 2 \
    benchmarks/repartition.py --ckpt ckpt --windows 16 --offline --compile-mode default --moments-tile tuned
```

Ours against the released code on one 64-frame clip of spin, offline, on any GPU model: the released code on one GPU,
then ours on one GPU and more (repeat the second command with `--nproc_per_node` 2 and 4):

```bash
python benchmarks/length.py --ckpt ckpt --method released --video examples/spin.mp4 --lengths 64 --repeats 3
torchrun --standalone --nproc_per_node 1 benchmarks/length.py --ckpt ckpt --method ours --video examples/spin.mp4 \
    --lengths 64 --warmup 3 --repeats 3 --compile-mode default
```

Offline time against the clip length, the released code and ours on two GPUs, one length per process (repeat for
`--lengths` 64, 128, 256 and 512, and stop at the first length that runs out of memory; on two GPUs a GPU out of
memory can leave the other waiting, so `timeout` ends it):

```bash
timeout 1h python benchmarks/length.py --ckpt ckpt --method released --lengths 128
timeout 1h torchrun --standalone --nproc_per_node 2 \
    benchmarks/length.py --ckpt ckpt --method ours --warmup 3 --lengths 128
```

The charts and tables (`results/figures/`):

```bash
python benchmarks/figures.py
```

## Results

Measured on NVIDIA L40 GPUs (two in one machine for the multi-GPU runs); other GPUs give other numbers.

| full profile | `released` | `compiled` | `compiled_fit` | `ours`, 1 GPU | `ours`, 2 GPUs |
|---|---|---|---|---|---|
| offline, 6 clips (s) | 38.4 | 34.5 | 18.9 | 16.4 | 8.2 |
| stream, geometric mean of 2 clips (frames/s) | 0.20 | 0.22 | 0.43 | 0.56 | 1.13 |
| offline rot err p99, worst clip (°) | 4.44 | 3.98 | 3.98 | 4.57 | 4.30 |

On the broad profile's 26 clips, ours on two GPUs is 4.76 times faster than the released code (geometric mean of the
per-clip speedups, range 4.45-5.19; 159.9 s against 33.7 s in all).

The stream on two GPUs is 1.59, 1.77, 1.93 and 2.05 times as fast as on one at windows of 8, 16, 32 and 64 frames,
and on four GPUs 3.58 and 3.88 times at 32 and 64.

The result files behind every number here, and the charts and tables drawn from them, are in `benchmarks/results/`.

## Credits

DROID videos: [DROID: A Large-Scale In-The-Wild Robot Manipulation Dataset](https://droid-dataset.github.io/),
CC BY 4.0; the first exterior camera's recording of each episode, unmodified. The episodes are listed in
`clips.json` and `fetch_droid.py`.
