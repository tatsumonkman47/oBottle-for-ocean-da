<!-- SPDX-License-Identifier: Apache-2.0 -->
# oBottle-for-DA

**Ocean-in-a-bottle for data assimilation.** A focused, collaborator-ready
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

The code targets a Python env with `torch`. `earth2grid` (NVIDIA) is a hard
dependency of the vendored core (HealPix grid projections) and must be installed
without build isolation:

```bash
pip install torch
pip install setuptools wheel
pip install --no-build-isolation https://github.com/NVlabs/earth2grid/archive/main.tar.gz
pip install -e .                 # installs cbottle + ocean_diffusion + ocean_inference
pip install -e '.[resampling]'   # optional: pyresample, for obs-tile resampling
pip install -e '.[notebooks]'    # optional: jupyter/matplotlib/cmocean/xrft/dask for the example notebooks
```

> **NYU Greene / Singularity users:** the runtime lives inside a Singularity
> container (`source /ext3/env.sh`), not the login-node Python. See
> `examples/train/train_ocean_diffusion.sh` for the exact `singularity exec`
> invocation.

## Train an ocean diffusion model

```bash
# Single GPU
python examples/train/train_ocean_diffusion.py

# Pick an experiment config (overlays examples/train/config/default.yaml)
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

Install the `[notebooks]` extra first. Set `REPO` and your data/checkpoint paths in
each notebook's first cell (outputs were cleared to keep the repo small).

| Notebook | What it shows |
|----------|---------------|
| `train_ocean_diffusion_demo.ipynb` | Minimal, data-free EDM training step (runs on CPU). |
| `try_to_pull_llc4320_data.ipynb` | Loading llc4320 zarr + resampling obs (SWOT/nadir) onto a local tile. |
| `sda_test.ipynb` | Score-based DA on a checkpoint: build OSSE obs → `run_inference` → PSD diagnostics. |
| `sda_adagn.ipynb` | SDA across the per-frame adaGN checkpoints, with the reference-SDA variants. |

## Lint & formatting

```bash
make lint       # ruff check/format --check + SPDX license header verification
make format     # ruff format + license-header fix
```

## License

Apache-2.0. This work is derived from NVIDIA cBottle; the `cbottle/` core
retains NVIDIA copyright notices. See `LICENSE.txt`.
