# oBottle SDA starter bundle

A small, portable collection for trying **score-based data assimilation (SDA)**
with the oBottle-for-ocean-da EDM diffusion models, without needing the full
llc4320 zarr archive (~300 GB) on disk.

Total size: **~320 MB**.

## Getting the bundle

> **The payload is not in git.** Only this README, `MANIFEST.txt`,
> `model_metadata.json`, and `build_bundle.py` are tracked — the weights,
> masks, climatology, and example patches are too large. A fresh clone has the
> directory but not its contents.
>
> **TODO (maintainers): publish the payload and put the link here.** Until then
> it has to be copied out-of-band. Unpack it so the tree matches "Contents"
> below, either at `<repo>/sda_starter_bundle/` or anywhere else with
> `export OBOTTLE_BUNDLE_DIR=/path/to/sda_starter_bundle`.

Verify what you have:

```bash
python -c "from cbottle.ocean_datasets.paths import resolve_bundle_dir; print(resolve_bundle_dir())"
```

## New to this? (30-second version)

- The **diffusion model** here is trained to generate realistic snapshots of the
  ocean surface — SSH (sea-surface height) and SST (sea-surface temperature).
- **Score-based data assimilation (SDA)** uses that trained model as a *prior*
  (what the ocean plausibly looks like) and combines it with a handful of real or
  simulated observations to reconstruct the full field. You get an *ensemble* of
  plausible answers, so uncertainty comes for free.
- This bundle is everything you need to try that from a small download: the
  trained weights, a few example ocean tiles to reconstruct, and satellite-style
  observation masks. Start with
  `examples/notebooks/10_sda_walkthrough_requires_bundle.ipynb`.

  No bundle yet? `examples/notebooks/00_train_demo.ipynb` and
  `01_sda_from_demo_checkpoint.ipynb` demonstrate the same method with no
  downloads at all.

## Contents

```
checkpoints/        2 pretrained models, EMA weights + config only (~91 MB each)
masks/              realistic OSSE observation masks (SWOT swath, ACSPO cloud)
climatology/        SST daily climatology (seasonal de-meaning of SST)
example_patches/    a few network-ready llc4320 truth patches per model
model_metadata.json full per-model config / hyperparameters
MANIFEST.txt        file listing with sizes and shapes
build_bundle.py     the script that assembles this bundle (see bottom)
```

### `checkpoints/`

Each `.pt` holds only `{step, config, ema_state_dict}` — exactly what
`ocean_inference.checkpoint.load_checkpoint` reads (plus the training `step`).
This is ~¼ the size of the raw training checkpoint (which also carries the
non-EMA model, the optimizer state, and wandb metadata). The `config` still
contains the `llc_standards` normalization constants, so nothing is lost for
inference.

| Model | Channels | Conditioned? | Train step | Notes |
|---|---|---|---|---|
| `perframe_adagn_11step_mindtime1hr_joint`   | SSH + SST | yes | **285,000** | Mature joint prior. The default in both example notebooks. |
| `perframe_adagn_11step_mindtime1hr_sshonly` | SSH       | yes | **195,000** | Mature SSH-only prior. |

Both are 11-frame (`T=11`), `128×128` tiles, per-frame AdaGN, with variable
(`nonuniform_offsets`, 1 h minimum) frame spacing. Their example patches carry a
`condition` tensor (see below).

Load:

```python
from ocean_inference.checkpoint import load_checkpoint
net, cfg = load_checkpoint(
    "checkpoints/perframe_adagn_11step_mindtime1hr_joint.pt", device="cuda")
```

### Model metadata / hyperparameters

The full per-model config is dumped to
[`model_metadata.json`](model_metadata.json). Summary:

**Shared architecture & training** (identical across both)

| | |
|---|---|
| Backbone | EDM `SongUNet`, per-frame AdaGN (`use_per_frame_adagn=True`) |
| `model_channels` / `channel_mult` / `num_blocks` | 96 / [1, 2, 2, 2] / 2 |
| Spatial / temporal attention resolutions | {16} / {16, 32} |
| Tile size `H×W`, frames `T` | 128×128, 11 |
| Calendar embed / label dim | 8 / 8 |
| Frame spacing | `nonuniform_offsets`, min 1 h, max span 336 h |
| Temporal-offset conditioning (`temporal_offset_channels`) | 32 |
| EDM noise: `sigma_data`, `sigma_min`–`sigma_max`, dist. | 1.0, 2e-4–200, log-uniform |
| Optimizer | lr 2e-4, batch 130, EMA decay 0.999, dropout 0.0, seed 42 |

**Per-model differences**

| Model | `outfields` | `num_channels` | step |
|---|---|---|---|
| `…mindtime1hr_joint`   | SSH, SST | 2 | 285,000 |
| `…mindtime1hr_sshonly` | SSH      | 1 | 195,000 |

The `condition` tensor is the 32-channel **temporal-offset encoding**
(`temporal_offset_channels=32`), *not* observations — the models take no
observational conditioning (`in_mask_list` all `none`), so they are clean
generative priors over the surface fields. `num_steps` in the config is the
*configured* training budget (2,000,000), not the saved step.

### `example_patches/`

Per model, a few `torch.save`d sample dicts drawn from that model's own
`LLC4320Adapter` — already in **normalized network units**, so they drop
straight into the SDA loop as ground truth:

```python
import torch
s = torch.load(
    "example_patches/perframe_adagn_11step_mindtime1hr_joint/patch_042.pt",
    weights_only=False)
truth = s["target"]                       # (C, T, H*W), normalized; T=11
C, T, HW = truth.shape
H = W = 128
truth = truth.reshape(C, T, H, W)
# s also carries second_of_day / day_of_year / time_offsets_hours / class_labels
# and a `condition` tensor.  s["_meta"] records model name, tile index,
# outfields, and shape.
```

The example notebooks `examples/notebooks/10_sda_walkthrough_requires_bundle.ipynb`
and `11_sda_adagn_models_requires_bundle.ipynb`
are already wired to this bundle: they call `resolve_bundle_dir()` and load the
checkpoint, patch, and masks from here — so they run without the llc4320 zarr
store, with no paths to edit. Each keeps the live `LLC4320Adapter(cfg)` path as
a commented alternative.

### `masks/`

`SWOT_science_6step.nc` (SSH swath) and `ACSPO_science_6step.nc` (SST cloud
mask). These example footprints are **6-frame**; since the bundled models are
`T=11`, tile/crop them to `T` frames before use:

```python
import xarray as xr
swath = xr.open_dataarray("masks/SWOT_science_6step.nc")
m = (swath * 0 + 1).fillna(0).values          # (6, H, W), 1 = observed
ssh_mask = m[[i % m.shape[0] for i in range(T)]]   # (T, H, W)
```

`11_sda_adagn_models_requires_bundle.ipynb` does exactly this. For quick smoke tests you can instead use
`ocean_inference.observations.build_random_mask`.

### `climatology/`

`SST_NP_daily_climatology.nc` — the daily SST climatology used to remove the
seasonal cycle. Provided for reference / de-normalization back to physical
units; the example patches are already normalized so you don't need it to run
SDA out of the box.

## Other trained models available

> The rest of this section is a **maintainer's index** of the authors' training
> runs. It refers to an outputs tree that only they have; it is here so the
> bundle can be regenerated or extended, not because you need it to use the
> bundle.

Many more trained checkpoints exist under the training outputs tree
(`<ckpt-root>/<timestamp>_experiment_<name>/`). To add any of them, pass
`--model <friendly-name>=<experiment_dir>` to `build_bundle.py` (repeatable),
or edit `DEFAULT_MODELS` in that script. A selection, by approximate latest
step:

| Field(s) | Experiment `<name>` suffix | `T` | Spacing | ~step |
|---|---|---|---|---|
| SSH + SST | `perframe_adagn_5step_mindtime1hr`   | 5  | nonuniform 1 h | 315k |
| SSH + SST | `perframe_adagn_5step_mindtime12hr`  | 5  | nonuniform 12 h | 145k |
| SSH + SST | `perframe_adagn_11step_mindtime1hr`  | 11 | nonuniform 1 h | 285k ✓ *(in bundle)* |
| SSH + SST | `perframe_adagn_11step_mindtime12hr` | 11 | nonuniform 12 h | 125k |
| SSH       | `perframe_adagn_11step_mindtime1hr_sshonly`        | 11 | nonuniform 1 h  | 195k ✓ *(in bundle)* |
| SSH       | `perframe_adagn_11step_mindtime1hr_sshonly_span504`| 11 | nonuniform, span ≤504 h | 215k |
| SSH       | `perframe_adagn_11step_fixed{1,12,24}hr_sshonly`   | 11 | fixed 1/12/24 h | ~140k |
| SST       | `perframe_adagn_11step_mindtime1hr_sstloss` | 11 | nonuniform 1 h | 150k |
| SSH + SST | `perchan_offsets_11step_1hr` (+ `_curr_jitter0..3`) | 11 | per-channel offsets | ≤45k |

(`perchan_offsets` models draw independent per-channel time offsets — useful
when SSH and SST observations are not co-temporal. They are still training.)

## Smaller models in training (for future use)

> Also maintainer-facing: a status snapshot as of **2026-07-21**, not a
> description of what is in the bundle. None of these ship yet.

A lighter **`mc64`** family (`model_channels=64` instead of 96) was training as
of that date — aimed at a smaller, faster bundle and lower-VRAM inference. Each
is `T=5`, fixed 12 h spacing, ~170 MB raw → **~42 MB stripped** (vs ~91 MB for
the `mc96` models):

| Field(s) | Experiment `<name>` suffix | notes |
|---|---|---|
| SSH + SST | `perframe_adagn_5step_fixed12hr_joint_mc64`   | small joint |
| SSH       | `perframe_adagn_5step_fixed12hr_sshonly_mc64` | small SSH-only |
| SST       | `perframe_adagn_5step_fixed12hr_sstonly_mc64` | small SST-only |
| U + V     | `perframe_adagn_5step_fixed12hr_uv_mc64`      | surface velocity (first uv models) |

There is also a full-size (`mc96`) **velocity** run
`perframe_adagn_5step_fixed12hr_uv` (U + V). All of these are early (≤10k steps)
as of 2026-07-21 and are **not** in the bundle yet — they'll be added once
matured. The `uv` models are the first to target surface currents rather than
SSH/SST.

## Notes

- `sigma_y` (observation noise) is in **normalized** units in this pipeline —
  the notebooks use ≈0.01 for SSH and SST.
- Both bundled models are pure generative priors (no observational
  conditioning); the `condition` tensor they consume is a temporal-offset
  encoding derived from the tile's frame times.
- `build_bundle.py` regenerates everything here (strip checkpoints, copy masks +
  climatology, extract patches, write metadata). It needs torch plus visibility
  of the training outputs tree and the llc4320 data, so it generally runs inside
  the training container. All source locations are flags or environment
  variables — run `python build_bundle.py --help`. Dropping a `--model` and
  re-running also cleans up the files for the models you removed.
