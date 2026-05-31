<!-- SPDX-License-Identifier: Apache-2.0 -->
# oBottle-for-DA

**Ocean-in-a-bottle for data assimilation.** A focused, collaborator-ready
toolkit for training EDM diffusion models of the ocean surface — sea-surface
height (SSH) + temperature (SST), from the llc4320 simulation.

This is a trimmed spin-off of an ocean-DA research fork of NVIDIA's
[cBottle](https://github.com/NVlabs/cBottle). The atmospheric / HealPix
super-resolution surface of cBottle is intentionally omitted; what remains is the
EDM/SongUNet backbone plus the ocean training code. The vendored core retains its
original `cbottle` import name and NVIDIA Apache-2.0 notices.

> **Data assimilation:** the score-based DA methods (windowed MultiDiffusion +
> MMPS and the classic MultiDiffusion+SDA baseline) are an active research branch
> and are **not** included here yet. This repo currently covers training only;
> the DA toolkit will be folded in once it stabilizes.

## Layout

```
src/
  cbottle/          Trimmed cBottle core: SongUNet + EDMPrecond (models/networks),
                    domain, loss, diffusion samplers, distributed utils, and the
                    llc4320 ocean dataset loader.
  ocean_diffusion/  Training package: build_model, Config, dataset adapters, helpers.
examples/
  train/            train_ocean_diffusion.py (+ SLURM wrapper, submit_chain.sh) and
                    config/ experiment YAMLs.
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
pip install -e .                 # installs cbottle + ocean_diffusion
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

## Lint & formatting

```bash
make lint       # ruff check/format --check + SPDX license header verification
make format     # ruff format + license-header fix
```

## License

Apache-2.0. This work is derived from NVIDIA cBottle; the `cbottle/` core
retains NVIDIA copyright notices. See `LICENSE.txt`.
