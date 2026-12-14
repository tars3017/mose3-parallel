# Measured results

The result files behind the numbers of `benchmarks/README.md` and the main README, as the scripts of `benchmarks/`
wrote them, and the charts and tables `figures.py` drew from them. To redraw them, from the repository root:

    python benchmarks/figures.py --results benchmarks/results --out <folder>

`code-manifest.txt` lists the SHA-256 of every file of the code that ran. This repository holds the same files,
apart from the two READMEs, `benchmarks/figures.py` (chart layout), `benchmarks/compare.py` (its output folder now
names the profile, as `compare/full/` and `compare/broad/` here), and the files changed since: `methods.py`, `common.py`,
`length.py` and `partition.py` gained options whose defaults run as before, and `repartition.py` is new.

NVIDIA L40 GPUs (300 W cap): two behind one PCIe switch for the two-GPU runs, four behind one PCIe switch for the
files named `*-4gpus` or `*-g4`. Times leave out compiling.

`partition/` and `figures/partition.pdf` were measured again with this repository's code, as `python
benchmarks/partition.py --ckpt ckpt --moments-tile tuned`: both partitions' fits with the moments kernel's column blocks
tuned for their tables, every fit checked identical to the release's blocks.

| folder | written by | contents |
|---|---|---|
| `run/full/`, `run/broad/` | `run.py` | every method on the full profile; the released code and ours on two GPUs on the broad profile |
| `compare/full/`, `compare/broad/` | `compare.py` | two runs compared clip by clip |
| `parity/` | `parity.py` | two and four GPUs against one GPU and the spread of one-GPU runs |
| `breakdown/`, `fit/`, `fit_steps/`, `fit_scaling/`, `partition/` | the scripts of the same name | the per-pixel SE(3) fit |
| `exchange/`, `scaling/`, `length/` | the scripts of the same name | the exchange between GPUs; stream speed against the window on 1, 2 and 4 GPUs; offline time against the clip length |
| `other_models/` | `other_models.py` | pi3 and VGGT-1B split across two GPUs |
| `throughput/`, `skippable/`, `reuse/`, `cache/` | the scripts of the same name | the network's throughput; skippable attention tiles; reuse between stream windows; a cached window's error |
| `figures/` | `figures.py` | every chart (PDF) and table (LaTeX) |

The reference answers and the saved samples are not included (they are large); `reference.py` and `run.py
--save-samples` recompute them.
