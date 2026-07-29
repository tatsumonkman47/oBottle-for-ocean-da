<!-- SPDX-License-Identifier: Apache-2.0 -->
# Portability refactor — change log

Everything on the `production` branch that was done to make this repo runnable
on a filesystem other than the original author's. Written for review: each
entry says what changed, why, and how it was verified.

**Branch:** `production` (from `main` @ `3d6728f`)

---

## The idea in one paragraph

Before, a dozen files each did their own path lookup against hardcoded absolute
paths, and choosing a dataset meant editing library code. Now every filesystem
location resolves through one function with one precedence order — **explicit
config field → environment variable → packaged default** — and the dataset is
selected by a string that can name either a built-in or your own factory. If a
path cannot be resolved, the error names both the config field and the
environment variable that would fix it.

---

## 1. Path resolution

### New: `src/cbottle/ocean_datasets/paths.py`

Single resolver for every data/asset location. Lives at the bottom of the
import graph (both `ocean_diffusion` and `ocean_inference` depend on `cbottle`)
so the dependency direction stays one-way. Raises `PathResolutionError`
(a `FileNotFoundError` subclass, so existing handlers still catch it).

| Function | Env var | Default |
|---|---|---|
| `resolve_data_dir` | `OBOTTLE_DATA_DIR` | none — required for `dataset=llc4320` |
| `resolve_patch_coords_path` | `OBOTTLE_PATCH_COORDS` | none — required for `dataset=llc4320` |
| `resolve_climatology_path` | `OBOTTLE_CLIMATOLOGY` | the copy packaged with `cbottle` |
| `resolve_bundle_dir` | `OBOTTLE_BUNDLE_DIR` | `<repo>/sda_starter_bundle` |

### Fixed: a `NameError` that made the loader unusable off-site

`claude_data_loaders.py` picked the SST climatology by testing three absolute
NYU paths in an `if/elif/elif` with **no `else`**. Off-site, `climpath` was
never bound and the next line raised `NameError: climpath` — not a path error,
just a crash. Two of those three paths no longer exist even on the original
machine.

The repo already ships the climatology at
`src/cbottle/ocean_datasets/data/SST_NP_daily_climatology.nc` (15 KB, declared
in `pyproject.toml` `package-data`) — but nothing read it. It is now the
default, so SST normalization needs **zero configuration** anywhere.

> Verified byte-identical to the file those paths pointed at:
> `md5 358314bc8da66817f5d32ab5396ea3a4` for the packaged copy, the bundle
> copy, and the live `/scratch` copy. The swap cannot change any numbers.

`llc4320_dataset` also gained a `climatology_path=None` keyword.

### Consolidated: three separate climatology lookups → one

| File | Was | Now |
|---|---|---|
| `claude_data_loaders.py` | 3 hardcoded paths, no `else` | `resolve_climatology_path()` |
| `ocean_inference/normalization.py` | own 3-path candidate list | re-exports the shared resolver |
| `ocean_inference/_vendor/transforms.py` | own 3-path list (which *disagreed* with the one above: `/home.ufs/` vs `/usr/home/`) | delegates to the shared resolver |

The two lists disagreeing meant training and inference could in principle read
different files while a docstring claimed they matched. That docstring also
cited `tests/test_normalizers_parity.py`, which does not exist in this repo —
corrected to describe the shared-resolver guarantee instead.

`_vendor/transforms.py` is vendored from upstream `swot_sda`, so the change is
marked `DIVERGENCE FROM UPSTREAM` in the docstring.

---

## 2. Dataset selection

### New: `src/ocean_diffusion/registry.py`

`cfg.dataset` now chooses the dataset:

| `dataset=` | Result |
|---|---|
| `dummy` | random tensors, no data needed — **the new default** |
| `llc4320` | the tiled-zarr dataset |
| `my_project.data:build` | your own factory, imported and called |

Users can also `register_dataset("name")` from their own code. Builders take
`(cfg, split)` and return a `torch.utils.data.Dataset`. Unresolvable names
produce an error listing the registered names and both ways to plug in your own.

### Back-compatibility

`use_real_data` (the boolean this replaces) still works. `load_config` calls
`_reconcile_dataset_selection`, which settles the two into one answer once,
rather than making every downstream reader guess:

- an explicitly-set `dataset` wins;
- otherwise an explicitly-set `use_real_data` picks between the two built-ins;
- `use_real_data` is then rewritten to match, so the training script's existing
  `if cfg.use_real_data` branches stay correct.

"Explicitly set" is determined from the merged sources, not from comparing
against the dataclass default — so `use_real_data=false` on the CLI is honoured
rather than mistaken for "unset".

### ⚠️ Judgment call worth your review

Flipping the default to `dummy` would have silently turned **all 17 experiment
configs** into dummy runs, since they inherited `use_real_data: true` from
`default.yaml`. Rather than leave that trap, each experiment config now declares
`dataset: llc4320` itself.

**What this means for you:** your runs now need `data_dir` / `patch_coords_path`
set, either in a config or as a one-time
`export OBOTTLE_DATA_DIR=... OBOTTLE_PATCH_COORDS=...`. The alternative was
keeping real data as the default, which breaks every fresh clone instead. Say
the word if you'd rather have it the other way.

---

## 3. Bug found by end-to-end testing

`train_ocean_diffusion.py` printed a dataset summary whose `elif` branch read
`np.load(cfg.patch_coords_path)` **without checking which dataset was built**.
With real data always on, it never fired; with `dataset=dummy` it crashed on
`FileNotFoundError: ''`. It would have hit any non-llc4320 dataset, including a
collaborator's own. Now keyed off `isinstance(train_dataset, LLC4320Adapter)`,
so dummy and user-registered datasets take a generic branch.

This is the one defect that compile-checking would not have caught — it only
appeared by actually running the training entry point.

---

## 4. Scripts and packaging

### `examples/train/train_ocean_diffusion.sh`

| Was | Now |
|---|---|
| `REPO_ROOT=/home/tm3076/...` | derived from the script's own location; `OBOTTLE_REPO` overrides |
| absolute `#SBATCH --output/--error` | relative; `submit_chain.sh` passes absolute paths so chains work from anywhere |
| `--account=torch_pr_432_courant` | removed — use `SBATCH_ACCOUNT` or add the line back |
| `--gres=gpu:h200:1` | `--gres=gpu:1` |
| hardcoded `.sif`, overlay, `/ext3/env.sh` | `OBOTTLE_SIF`, `OBOTTLE_OVERLAY`, `OBOTTLE_ENV_SETUP` (defaults unchanged for Greene) |
| unconditional `--bind /opt/slurm /var/run/munge /scratch` | only binds paths that exist on the host |
| — | `OBOTTLE_SIF=""` runs without a container at all |

The container and no-container paths share one `INNER_CMD` heredoc, so they
cannot drift apart.

### `sda_starter_bundle/build_bundle.py`

Five module-level absolute constants (including two pointing into
`../cBottle-for-ocean-DA`, which no collaborator has) replaced with `argparse`
+ env vars: `--ckpt-root`, `--mask-dir`, `--climatology`, `--out`, `--model
NAME=DIR` (repeatable), `--patch-indices`. Missing required paths produce a
usage error explaining what they are. The docstring now leads with "this is for
whoever maintains the published bundle — you do not need it to *use* the bundle".

### `pyproject.toml`

Added the undeclared imports: `geopandas` + `shapely` → `[resampling]`; new
`[training]` extra for `wandb` + `conflictfree`. (`matplotlib`/`xrft`/`dask`
were already covered by `[notebooks]`, which is where `_vendor/metrics.py`'s
module-level imports land.)

### `config.py`

`conflict_free_lib_path` no longer defaults to a personal ConFIG checkout — it
is an empty escape hatch, with `pip install conflictfree` the normal route.
ConFIG and `interp_utils` now raise actionable `ImportError`s naming the fix
instead of bare `ModuleNotFoundError`s.

---

## 5. Notebooks

All four had `REPO = "/projects/rps/kss3/shaferlab/tatsu/..."` hardcoded. Now
auto-detected from the notebook's own location (`OBOTTLE_REPO` overrides), and
the `sda_*` notebooks get `BUNDLE` from `resolve_bundle_dir()`. **Nothing to
edit before running.**

Setup is split into two cells — a path bootstrap, then imports — which is both
better structure and what removes the `E402` lint noise. Duplicated
`sys.path.insert` lines (in what are now `11_sda_adagn_models_requires_bundle` and
`20_llc4320_data_requires_full_dataset`) dropped.
Markdown that said "set `REPO` in the first code cell" updated.

---

## 6. Docs

- **README** — new "Pointing the code at your data" table (config field / env
  var / default for all five locations); "Training on your own dataset" section
  for the registry; a zero-data verification command; container guidance
  rewritten around the env vars.
- **`sda_starter_bundle/README.md`** — new "Getting the bundle" section stating
  plainly that the payload is not in git, **with a `TODO` for the download link
  you still need to supply**. The two maintainer-facing sections are now marked
  as such, and the "in training" section is dated rather than written as present
  tense.
- **`docs/ocean-training.md`** — `use_real_data=false` → `dataset=dummy`; added
  `registry.py` to the file map.
- Vendored-code provenance docstrings no longer print absolute
  `/projects/rps/kss3/...` paths; they name the upstream package instead.

---

## Verification

All of it run in the training container (`cuda12.8.1-cudnn9.8.0`, torch 2.10.0),
not just compile-checked.

| Check | Result |
|---|---|
| 18 unit checks — path precedence, env overrides, error text, config reconciliation, registry resolution | pass |
| Fresh-clone training, no data configured | trains, `Dataset: OceanDataset [dummy], 2000 samples` |
| Real llc4320 via `OBOTTLE_*` env vars | trains, 408 patches, **loss 1.3527 — identical to before the refactor** |
| SLURM wrapper, container branch | trains, log written, `REPO_ROOT` auto-derived |
| SLURM wrapper, `OBOTTLE_SIF=""` branch | trains |
| `build_bundle.py` full rebuild into scratch | 380 MB ckpt → 95 MB EMA-only; patch extracted from real data; artifacts reload correctly |
| Inference: bundle + checkpoint + normalizers | loads; SSH round-trip error 1.2e-07 |
| Notebook setup cells, executed in order | all resolve `repo` / `BUNDLE` |
| `ruff` | **84 → 53 errors** (E401 −2, E402 −28, F811 −1); none added |
| `ci/check_licenses.py` | pass |

The two training losses matching to four decimals is the load-bearing check: it
confirms the climatology swap and the dataset-layer rewrite changed no numbers.

---

## Still open

0. **`20_llc4320_data_requires_full_dataset.ipynb` still contains absolute data paths.**
   This is the one place they remain, and it is deliberate: the cells open raw
   llc4320 zarr stores, ACSPO SST swaths, SWOT L3 files, and orbit shapefiles
   at `/scratch/tm3076/...` and `/projects/rps/kss3/...`. No portable default
   exists — a collaborator will not have these products at all, and the literal
   paths at least show the expected shape of each input. The notebook's opening
   markdown now says explicitly that these must be replaced. Worth doing later:
   hoist them into one clearly-marked cell of variables (with `OBOTTLE_*`
   fallbacks) so they are changed in one place rather than across ~10 cells.
   Not done here because the cells cannot be executed for verification without
   the underlying data.

1. **The bundle download link.** Flagged in **two** places, both of which need
   the URL once it exists: an `[!IMPORTANT]` callout in the top-level `README.md`
   (notebooks section) and the "Getting the bundle" section of
   `sda_starter_bundle/README.md`. Until it is filled in, a collaborator with a
   fresh clone cannot run the `sda_*` notebooks. The hosting choice is yours —
   release asset, Zenodo DOI, or Globus.
2. **Should `build_bundle.py` ship at all?** It is now fully parameterised, but
   it only means anything to someone holding the training outputs tree.
3. **Pre-existing lint debt** — 53 findings, all inherited from `main`
   (undefined names in the bundle SDA notebooks, unused imports). Untouched here to keep
   this diff about portability.
4. **No test suite.** The 18 checks above live in a scratch script, not in the
   repo. A `tests/` directory with the normalizer-parity test that
   `normalization.py` used to reference would be a good next step.
5. **Silent hang outside `sbatch`.** Running `train_ocean_diffusion.py` directly
   inside a SLURM allocation without `srun` picks up `SLURM_NTASKS` and blocks
   forever in `init_process_group` waiting for ranks that never launch. Correct
   under `sbatch`, confusing otherwise. Pre-existing; a guard would be cheap.
