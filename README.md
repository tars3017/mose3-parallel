# Exact multi-GPU inference for MoSE3

MoSE3 predicts a world-space SE(3) motion for every pixel of a monocular video. This repository runs the same model
several times faster: it splits a clip's frames across GPUs and computes MoSE3's per-pixel SE(3) fit as one
attention kernel, and its outputs equal the original's up to floating-point rounding.

**Source.** This repository is built on the official MoSE3 code,
[mose3-tracker/MoSE3](https://github.com/mose3-tracker/MoSE3) (paper:
[MoSE3: Learning World-Space SE(3) at Every Pixel](https://arxiv.org/abs/2610.03716), weights:
[mose3-tracker/MoSE3](https://huggingface.co/mose3-tracker/MoSE3)). The model, its weights, `inference.py` and the
visualization tools are theirs. This repository adds:

| part | what |
|---|---|
| `mose3/parallel/` | the multi-GPU runtime: frames split across GPUs, attention across frames exchanged around the GPUs, the SE(3) fit as one attention kernel divided by pixels |
| `inference_parallel.py` | `inference.py` on several GPUs, offline and as a sliding-window stream |
| `benchmarks/` | every measurement behind the numbers below, each with its command |
| changes to MoSE3's files | `mose3/models/layers/attention.py`: an attention function each layer can replace; `mose3/utils/geometry.py`: the focal-length fit can add its sums over GPUs; `mose3/models/mose3.py`: `encode` / `forward_encoded`, the list of layers that attend across frames, the rigidity embedding for chosen frames. Unused, they leave MoSE3 unchanged |

## How it works

- **Frames split across GPUs.** Every step of MoSE3 but two looks at one frame at a time. Attention across frames
  passes each GPU's keys and values around the GPUs while each GPU attends over the ones it holds, and merges the
  parts exactly (log-sum-exp); the focal-length fit adds its sums over the GPUs.
- **The SE(3) fit as attention.** The fit weights a pool of reference pixels by a softmax over rigidity-embedding
  similarities and needs only weighted averages of their coordinates and products: an attention whose values are
  these moments, followed by a 4x4 eigenproblem per pixel and frame. One kernel computes the moments without storing
  the weights, a second solves the eigenproblems in registers, and the pixels are divided among the GPUs.
- **Exact.** Nothing is skipped or approximated. On two GPUs the outputs differ from one GPU's about as much as one
  GPU's differ from themselves when the same computation is reordered (`benchmarks/parity.py`).

## Results

| NVIDIA L40 (300 W), 6 clips of 30-40 frames, 2 streams | MoSE3 `inference.py` | this repository, 1 GPU | 2 GPUs |
|---|---|---|---|
| offline, all clips (s) | 38.4 | 16.4 | 8.2 |
| stream, 32-frame window (frames/s, geometric mean) | 0.20 | 0.56 | 1.13 |

On 26 clips from 13 DROID labs and MoSE3's examples, two GPUs are 4.76 times faster than `inference.py` (geometric
mean, range 4.45-5.20). Source: `benchmarks/run.py` on the `full` and `broad` profiles (`results/run/`);
`benchmarks/README.md` gives the command of this and every other number. Times leave out compiling: `--compile`
spends several minutes on the first calls of every new input shape, so it pays off for streams and for many clips of
one size.

## Installation

```bash
conda create -n mose3 python=3.10 -y
conda activate mose3
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126   # tested with CUDA 12.6
pip install -r requirements.txt
pip install -r requirements_demo.txt   # optional: the interactive 3D viewer
pip install -e .                       # makes mose3 importable from anywhere
```

Download MoSE3's weights from Hugging Face into `ckpt/`:

```bash
hf download mose3-tracker/MoSE3 --local-dir ckpt
```

## Run

On several GPUs (one process per GPU, launched by `torchrun`):

```bash
# frames split across 2 GPUs -> outputs/spin/predictions.npz, the same file as inference.py writes
torchrun --standalone --nproc_per_node 2 inference_parallel.py --ckpt ckpt --video examples/spin.mp4 --num_frames 40

# a 32-frame window sliding over the video, the newest frame as the query; prints frames per second
torchrun --standalone --nproc_per_node 2 inference_parallel.py --ckpt ckpt --video examples/spin.mp4 \
    --stream --window 32 --compile --output_dir outputs/spin-stream
```

On one GPU, MoSE3's own scripts work unchanged:

```bash
python inference.py --ckpt ckpt --video examples/spin.mp4 --num_frames 40   # -> outputs/spin/predictions.npz
python visualize.py --clip outputs/spin                                      # 2D videos of tracks, SE(3), rigidity
python visualize_viser.py --clip outputs/spin --port 8080                    # interactive 3D viewer
```

`--help` lists every option. The SE(3) fit's pixel-distance weight (`--se3_dist_weight`) is not supported on
several GPUs.

## Sources and acknowledgements

- [MoSE3](https://github.com/mose3-tracker/MoSE3): the model, its weights, `inference.py` and the visualization
  tools. MoSE3 in turn uses [π³](https://github.com/yyfz/Pi3) as its frozen geometry branch and contains code from
  [DINOv2](https://github.com/facebookresearch/dinov2), [CroCo](https://github.com/naver/croco),
  [DUSt3R](https://github.com/naver/dust3r) and [marepo](https://github.com/nianticlabs/marepo).
- The benchmark videos: MoSE3's examples and episodes of the [DROID](https://droid-dataset.github.io/) robot dataset
  (CC BY 4.0), listed in `benchmarks/clips.json`.
- `benchmarks/other_models.py` also runs [VGGT](https://github.com/facebookresearch/vggt) (an optional install).
- The attention kernel follows [FlashAttention-2](https://arxiv.org/abs/2307.08691); the exchange around the GPUs is
  ring attention ([Liu et al. 2023](https://arxiv.org/abs/2310.01889)); `benchmarks/exchange.py` compares it with
  [DeepSpeed-Ulysses](https://arxiv.org/abs/2309.14509).

If you use MoSE3, cite its paper:

```bibtex
@inproceedings{cheng2026mose3,
  title     = {{MoSE3}: Learning World-Space {SE(3)} at Every Pixel},
  author    = {Cheng, Jiahuan and Li, Zhiyi and Xia, Tian and
               Cai, Ruojin and Du, Yilun and Wang, Qianqian},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```

## License

As MoSE3: the code is released under the BSD 3-Clause license, except for a few third-party files that keep their
own licenses (some non-commercial), listed in [LICENSE](LICENSE). The model weights include π³'s weights and are
released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
