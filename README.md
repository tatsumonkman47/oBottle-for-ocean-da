<!-- SPDX-License-Identifier: Apache-2.0 -->
# oBottle-for-ocean-da

**Ocean-in-a-bottle for data assimilation.** A focused, modification-ready
toolkit for (1) training EDM diffusion models of the ocean surface — sea-surface
height (SSH) + temperature (SST), from the llc4320 simulation — and (2) running
score-based data assimilation against them.

This is a trimmed spin-off of an ocean-DA research fork of NVIDIA's
[cBottle](https://github.com/NVlabs/cBottle). The atmospheric / HealPix
super-resolution surface of cBottle is intentionally omitted; what remains is the
EDM/SongUNet backbone plus the ocean training and inference code. The vendored
core retains its original `cbottle` import name and NVIDIA Apache-2.0 notices.

> **Scope note:** this repo includes the **score-based SDA** path
> (`ocean_inference`: an [azula](https://github.com/probabilists/azula)-based
> denoiser bridge with MMPS / DDIM samplers and OSSE observations). The
> **windowed MultiDiffusion + MMPS** method is a separate active research branch
> and is intentionally **not** included here yet.

## Layout

```
src/
  cbottle/          Trimmed cBottle core: SongUNet + EDMPrecond (models/networks),
                    domain, loss, diffusion samplers, distributed utils, and the
                    llc4320 ocean dataset loader.
  ocean_diffusion/  Training package: build_model, Config, dataset adapters, helpers.
  ocean_inference/  Score-based data assimilation on trained checkpoints (azula):
                    load_checkpoint, EDMPrecondDenoiser, MMPS/DDIM samplers,
                    run_inference, OSSE observations, and obs-tile resampling.
examples/
  train/            train_ocean_diffusion.py (+ SLURM wrapper, submit_chain.sh) and
                    config/ experiment YAMLs.
  notebooks/        Example notebooks: data loading, SDA, and a training demo.
docs/               Ocean-training notes (docs/ocean-training.md).
```

## Installation

The code targets a Python env with `torch`:

```bash
pip install torch
pip install -e .                 # installs cbottle + ocean_diffusion + ocean_inference
pip install -e '.[training]'     # optional: wandb, conflictfree (ConFIG gradients)
pip install -e '.[resampling]'   # optional: pyresample/geopandas/shapely, for obs-tile resampling
pip install -e '.[notebooks]'    # optional: jupyter/matplotlib/cmocean/xrft/dask for the example notebooks
```

Check it works — this trains on synthetic data and needs no dataset at all:

```bash
python examples/train/train_ocean_diffusion.py num_steps=10 wandb_enabled=false
```

### Pointing the code at your data

Nothing in this repo hardcodes a filesystem location. Paths resolve in one
order everywhere — **explicit config field → environment variable → packaged
default** — and anything unresolved raises an error naming both the config
field and the variable to set.

| What | Config field | Environment variable | Default |
|------|--------------|----------------------|---------|
| Tiled zarr training data | `data_dir` | `OBOTTLE_DATA_DIR` | *(none — required for `dataset=llc4320`)* |
| Tile-centre coordinates `.npy` | `patch_coords_path` | `OBOTTLE_PATCH_COORDS` | *(none — required for `dataset=llc4320`)* |
| SST daily climatology | `climatology_path` | `OBOTTLE_CLIMATOLOGY` | shipped with `cbottle` |
| SDA starter bundle | — | `OBOTTLE_BUNDLE_DIR` | `<repo>/sda_starter_bundle` |
| Repo root (notebooks, SLURM) | — | `OBOTTLE_REPO` | auto-detected |

So a typical setup is a one-time export:

```bash
export OBOTTLE_DATA_DIR=/your/path/pytorch_learning_tiles
export OBOTTLE_PATCH_COORDS=/your/path/pytorch_learning_tiles/FULL_PACIFIC_coords.npy
```

> **No `earth2grid` dependency.** This ocean fork uses only planar (`Plane`)
> grids, so the upstream cBottle **HealPix** grid path (`mixing_type="healpix"`,
> `HealPixDomain`, the `SongUNetHPX*` builders) and its `earth2grid` dependency
> have been removed to keep the repo slim. If you need HealPix / global
> atmospheric models, use NVIDIA's full [cBottle](https://github.com/NVlabs/cBottle).

> **Running under a container?** `examples/train/train_ocean_diffusion.sh`
> wraps training in Singularity/Apptainer. The image, overlay, and env-setup
> script are all environment variables (`OBOTTLE_SIF`, `OBOTTLE_OVERLAY`,
> `OBOTTLE_ENV_SETUP`) whose defaults match NYU Greene; set `OBOTTLE_SIF=""`
> to skip the container entirely and run against a module- or conda-provided
> Python.

## Train an ocean diffusion model

### Quickstart — start here if you're new or training on your own data

Before the production entry point below, get oriented with the beginner-friendly
wrapper. It exposes every major design choice as a documented knob or a
pluggable factory, with a simplified training loop (no DDP / SLURM / ConFIG) and
inline references to the papers in [References & background](#references--background)
explaining *why* the defaults are what they are.

| Script | What it's for |
|--------|---------------|
| `examples/train/train_quickstart.py` | A single, heavily-commented `run_training(...)`. Swap the dataset, network, LR schedule, or loss by passing a factory callable; toggle wandb and tune σ / model size via the `Config`. Runs out of the box on dummy data (CPU) — `python examples/train/train_quickstart.py`. |
| `examples/train/zarr_dataset_example.py` | End-to-end template for training from an on-disk `.zarr` store of tiled samples: writes a synthetic store, then streams it with a `ZarrTileDataset` that returns the expected sample dict. Copy this to plug in your own data. |

Graduate to `train_ocean_diffusion.py` once you need multiple GPUs, preemptible
SLURM jobs, or per-channel (ConFIG) gradients — both paths share the same
`build_model` / `build_dataset` / `EDMLoss` building blocks, so configs and
checkpoints are compatible.

### Production training

```bash
# Single GPU, synthetic data (no dataset needed — the shipped default)
python examples/train/train_ocean_diffusion.py

# Your own data: llc4320 tiles (data_dir / patch_coords_path, or the env vars)
python examples/train/train_ocean_diffusion.py dataset=llc4320

# Pick an experiment config (overlays examples/train/config/default.yaml).
# Each experiment config sets dataset=llc4320 itself.
python examples/train/train_ocean_diffusion.py \
    config=examples/train/config/experiment_nonuniform_offsets_spanlabel.yaml

# Override any field on the CLI (OmegaConf dot-notation)
python examples/train/train_ocean_diffusion.py lr=1e-4 model_channels=96 wandb_enabled=false

# Multi-GPU
torchrun --nproc_per_node 4 examples/train/train_ocean_diffusion.py

# Chained SLURM jobs (auto-resume across legs)
bash examples/train/submit_chain.sh 5 "" \
    "config=config/experiment_fixedstride_base.yaml" \
    outputs/pointers/fixedstride_base.txt
```

Config loading order (later wins): dataclass defaults
(`src/ocean_diffusion/config.py`) → `examples/train/config/default.yaml` →
`config=...` experiment YAML → remaining CLI overrides.

### Training on your own dataset

`cfg.dataset` selects the dataset and accepts either a registered short name or
a dotted path to your own factory — no edits to this repo either way.

| `dataset=` | What you get |
|------------|--------------|
| `dummy` | Random tensors in the right shape. No data needed. **Default.** |
| `llc4320` | The tiled-zarr ocean dataset (needs `data_dir` + `patch_coords_path`). |
| `my_project.data:build` | Your own factory, imported and called. |

For the third form, write a function taking `(cfg, split)` and returning a
`torch.utils.data.Dataset`:

```python
# my_project/data.py
def build(cfg, split):
    return MyTiles(root=cfg.data_dir, split=split)
```

```bash
python examples/train/train_ocean_diffusion.py dataset=my_project.data:build
```

Your `__getitem__` should return the sample dict the training loop expects — a
`target` of shape `(C, T, H*W)`, plus optional `condition`, `class_labels`,
`second_of_day`, `day_of_year`, and `time_offsets_hours`.
`examples/train/zarr_dataset_example.py` is a complete worked example, and
`src/ocean_diffusion/registry.py` documents the contract. If you would rather
register a short name than use a dotted path, call `register_dataset("my_tiles")`
from your own code.

### Example training configs

| Config | What it demonstrates |
|--------|----------------------|
| `experiment_fixedstride_base.yaml` | Simplest base model: fixed time stride, no per-frame adaGN. |
| `experiment_vanilla_no_calendar.yaml` | Vanilla model with **all** time-of-year conditioning removed. |
| `experiment_perframe_adagn*.yaml` | Per-frame adaGN conditioning (incl. fixed-stride SSH-only controls). |
| `experiment_nonuniform_offsets_spanlabel*.yaml` | Flagship: non-uniform per-frame time offsets + span label. |

## Data assimilation (`ocean_inference`)

Score-based DA runs against a trained checkpoint and is built on
[azula](https://github.com/probabilists/azula). The core flow:

```python
import torch
from ocean_inference import load_checkpoint, build_osse_observation, build_sampler, run_inference

device = torch.device("cuda")
net, cfg = load_checkpoint("/path/to/checkpoints/checkpoint_latest.pt", device=device)
# ... build an OSSE observation (truth + mask + noise) and a sampler (MMPS/DDIM),
#     then run_inference(...) to draw an assimilated ensemble. See the notebooks.
```

`ocean_inference` also bundles observation-tile resampling
(`ocean_inference.resampling` / `nadir_resampling` / `swot_resampling`, install the
`[resampling]` extra) to project raw L3/L4 products onto the local 4-km AEQD tile
that matches the training patches.

## Example notebooks (`examples/notebooks/`)

Install the `[notebooks]` extra first. Paths are detected from each notebook's
own location, so there is nothing to edit before running — override with
`OBOTTLE_REPO` / `OBOTTLE_BUNDLE_DIR` if your layout differs. (Outputs were
cleared to keep the repo small.)

The filename prefix tells you what a notebook needs. **`0x` notebooks require
nothing at all** — start there.

### `0x` — self-contained, no downloads

Run these two in order; the first writes a model file the second reads.

| Notebook | What it shows |
|----------|---------------|
| `00_train_demo.ipynb` | Train a small EDM diffusion model on synthetic "toy ocean" data, and save it. Heavily commented for newcomers. ~1 min on GPU, ~4 min on CPU. |
| `01_sda_from_demo_checkpoint.ipynb` | Take that model and reconstruct a full field from 5% noisy observations — the complete SDA loop, scored against known truth. |

Together they walk through the whole method end to end with no data
dependencies. The API calls are identical to the ones used with the production
models, so what you learn here transfers directly.

### `1x` — needs the starter bundle

Pretrained llc4320 weights, real SWOT swath and cloud masks. See the bundle note
above for how to obtain it.

| Notebook | What it shows |
|----------|---------------|
| `10_sda_walkthrough_requires_bundle.ipynb` | Score-based DA on a pretrained checkpoint: OSSE obs → `run_inference` → PSD diagnostics. |
| `11_sda_adagn_models_requires_bundle.ipynb` | SDA across the per-frame adaGN checkpoints, with the reference-SDA variants. |

### `2x` — needs the full llc4320 archive

| Notebook | What it shows |
|----------|---------------|
| `20_llc4320_data_requires_full_dataset.ipynb` | Loading llc4320 zarr + resampling raw SWOT/nadir observations onto a local tile. **Contains the original author's absolute paths** — replace them with your own. |

> [!IMPORTANT]
> **The ~320 MB bundle payload is not in git, and no download link is published
> yet.** Only `build_bundle.py`, `MANIFEST.txt`, `model_metadata.json`, and the
> bundle README are tracked — a fresh clone gets the directory but not its
> contents, so the two `sda_*` notebooks will not run until the payload is in
> place.
>
> **TODO (maintainers): publish the payload and put the URL here and in
> `sda_starter_bundle/README.md`.** Until then it has to be copied
> out-of-band — ask the authors. Unpack it so the tree matches the "Contents"
> section of `sda_starter_bundle/README.md`, either at
> `<repo>/sda_starter_bundle/` or anywhere else via
> `export OBOTTLE_BUNDLE_DIR=/path/to/sda_starter_bundle`.
>
> Check what you have (after `pip install -e .`):
> ```bash
> python -c "from cbottle.ocean_datasets.paths import resolve_bundle_dir; print(resolve_bundle_dir())"
> ```
> It prints the resolved directory, or an error explaining how to point at one.

## References & background

The training recipe and the network in this repo come from two papers. Both are
worth reading to understand the design choices, and the quickstart scripts cite
them inline (`[1]` and `[2]`) next to the knobs they justify.

- **EDM — Karras, Aittala, Aila, Laine (2022).** *Elucidating the Design Space of
  Diffusion-Based Generative Models.* NeurIPS 2022.
  [arXiv:2206.00364](https://arxiv.org/abs/2206.00364).
  Supplies the **training recipe**. A clean field `y` has Gaussian noise added at
  a random scale σ (`x = y + σ·n`) and the network is trained to denoise it.
  Because `n = (x − y)/σ`, predicting the noise and predicting the clean image
  are the *same* task up to a σ-dependent rescaling — so EDM trains a denoiser
  directly and folds that rescaling into the `EDMPrecond` preconditioning
  (`c_skip`/`c_out`/`c_in`), which keeps the network's input and target
  unit-scale at every noise level for stable training. EDM also specifies the
  σ-weighted loss and the ρ=7 sampling schedule. The `sigma_min` / `sigma_max` /
  `sigma_data` config knobs are EDM parameters.
- **cBottle — Brenowitz et al. (2025).** *Climate in a Bottle* (cBottle).
  [arXiv:2505.06474](https://arxiv.org/abs/2505.06474).
  Supplies the **network**. A generative foundation model for global km-scale
  climate data; this repo vendors its `SongUNet` backbone, the spatial grid
  "mixing" over a planar (`Plane`) domain, the temporal-attention blocks, and the
  `EDMPrecond` wrapper. oBottle-for-ocean-da adapts these from global atmospheric
  fields to ocean surface fields (SSH / SST) for data assimilation, building on
  NVIDIA's [cBottle](https://github.com/NVlabs/cBottle) (whose HealPix grid path
  is omitted here).

## Lint & formatting

```bash
make lint       # ruff check/format --check + SPDX license header verification
make format     # ruff format + license-header fix
```

## Acknowledgements

The slim, education-focused packaging of this repo — distilling the research
implementation in `../cBottle-for-ocean-DA` into beginner-friendly training
wrappers (`examples/train/train_quickstart.py`, `zarr_dataset_example.py`),
trimming the HealPix / `earth2grid` surface, and writing the documentation —
was adapted with [Claude Opus 4.8](https://www.anthropic.com/claude) (Anthropic),
working from the original research code and direction by the authors.

## License

Apache-2.0. This work is derived from NVIDIA cBottle; the `cbottle/` core
retains NVIDIA copyright notices. See `LICENSE.txt`.
