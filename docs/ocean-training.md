# Ocean diffusion training (llc4320)

**What this covers.** How to *train* the diffusion models — the step before data
assimilation. The model learns to generate realistic ocean-surface snapshots
(SSH + SST) from the llc4320 simulation; later, `ocean_inference` uses a trained
model to reconstruct fields from sparse observations (see the `sda_*` notebooks).

If you only want to *run* SDA with an already-trained model, you don't need this
doc — start with `sda_starter_bundle/README.md`. Read on to train your own models
or to understand the time-conditioning options.

The training script (`examples/train/train_ocean_diffusion.py`) is intentionally a
thin entry point; the reusable pieces live in a small package under
`src/ocean_diffusion/`.

## Layout

```
examples/train/                # training scripts + experiment configs
├── train_ocean_diffusion.py   # entry point: imports, config load, train()
├── train_ocean_diffusion.sh   # SLURM wrapper (Singularity, auto-resume, signal forwarding)
├── submit_chain.sh            # submit N sequential jobs via SLURM dependencies
├── sample_visualizer.py       # rank-0 sample visualisation during training
├── config/
│   ├── default.yaml                  # all defaults — edit here for global changes
│   ├── experiment_inverse_dtime.yaml      # 1/dtime weighting over [6,12,24]
│   ├── experiment_uniform_dtime.yaml      # uniform weighting over [6,12,24]
│   ├── experiment_inverse_dtime_wide.yaml # 1/sqrt(dtime) over [1,6,12,24,48]
│   ├── experiment_uniform_dtime_wide.yaml # uniform over [1,6,12,24,48]
│   ├── experiment_perframe_adagn.yaml     # per-frame adaGN + 32x32 temporal attn
│   └── experiment_perframe_adagn_11step_fixed{1,6,12,24}hr_sshonly.yaml  # fixed-stride baselines for the non-uniform flagship
└── outputs/                   # per-run output dirs (<timestamp>_<experiment_name>)
    └── pointers/              # per-chain checkpoint pointer files

src/ocean_diffusion/           # reusable package (installed by `pip install -e .`)
├── config.py     # Config dataclass + load_config()
├── datasets.py   # OceanDataset, _RandomTimeLLCWrapper, LLC4320Adapter
├── registry.py   # build_dataset + register_dataset (cfg.dataset dispatch)
└── utils.py      # sinusoidal_time_encoding, get_learning_rate
```

## Configuration

Configs are layered (later sources win):

1. `Config` dataclass defaults (`src/ocean_diffusion/config.py`)
2. `examples/train/config/default.yaml`
3. `config=path/to/experiment.yaml` pseudo-CLI arg (optional)
4. Remaining CLI dotlist overrides (e.g. `lr=1e-4 num_steps=50000`)

Override examples (run from the repo root):

```bash
python examples/train/train_ocean_diffusion.py lr=1e-4 batch_size=120
python examples/train/train_ocean_diffusion.py config=examples/train/config/experiment_inverse_dtime.yaml
python examples/train/train_ocean_diffusion.py config=examples/train/config/experiment_uniform_dtime.yaml num_steps=50000
```

Key knobs worth knowing:

- `seed` — base RNG seed; offset by rank and worker id internally so two runs with the same seed see the same patch order and `mid_t` draws.
- `experiment_name` — appended to the output dir (`outputs/<timestamp>_<name>/`) so concurrent runs don't collide.
- `llc_dtime_choices` — list of temporal strides (hours) to draw from per sample.
- `llc_dtime_weights` — per-stride sampling weights (auto-normalised). Empty list ⇒ default `1/dtime` weighting so every underlying hour is equally likely to be a sample centre across strides.
- `random_time_sampling` — `true` (default) draws `mid_t` uniformly from `[time_range_start, time_range_end)` on every `__getitem__`. `false` falls back to the legacy `ConcatDataset`-on-a-fixed-grid path.
- `temporal_offset_channels` — number of sinusoidal condition channels encoding per-frame time offsets from frame 0 (must be even). Default 8 (4 sin/cos pairs, log-spaced periods 1–720 h). These are concatenated to the spatial condition tensor so the UNet can see the actual inter-frame gap at every resolution. Bumping to 16 or 32 gives finer offset resolution and pairs well with non-uniform offset training; note that changing this value makes old checkpoints incompatible (first-layer input width changes).
- `span_label_channels` — number of extra sinusoidal dims appended to `class_labels`, carrying a compressed encoding of the per-sample window span (`max_offset − min_offset` in hours). 0 (default) = off, `class_labels` stays zero and existing checkpoints load unchanged. Non-zero enables a global scale tag that flows through `map_label` into every block's time-embedding (see "Global window-span label" below). Superseded by `use_per_frame_adagn` for new experiments.
- `span_label_max_hours` — span value that maps to the top of the sinusoidal range; default 720 h (30 days) matches the existing temporal-coverage ceiling.
- `use_per_frame_adagn` — when `true`, each residual block receives a distinct adaGN scale/shift per time frame (rather than the same conditioning for all frames). A 64-dim `FourierEmbedding` of the cumulative time offset (hours / 720) is projected into `emb_channels` and added to the global noise embedding before the encoder loop. The projection is initialised to zero so training starts from the same state as `false`. Requires `time_offsets_hours` to be present in each batch (always true for non-uniform-offset and random-stride datasets). Not backward-compatible with old checkpoints when toggled (the two new linear layers change the checkpoint structure).
- `time_sampling_mode` — `"uniform_stride"` (default): draw one dtime from `llc_dtime_choices` per sample, frames equally spaced. `"nonuniform_offsets"`: per sample, build a grid `{0, min, 2*min, ...}` up to a per-sample max span drawn uniformly over grid points in `[min*(T-1), nonuniform_max_span_hours]`, draw `T-1` distinct offsets from that grid without replacement, prepend 0, and sort ascending. Frame 0 is always anchored at offset 0.
- `nonuniform_minimum_offset_hours` — minimum time discretization (hours) for `nonuniform_offsets` mode. All drawn offsets are multiples of this value.
- `nonuniform_max_span_hours` — cap on the total window span. Must be `>= nonuniform_minimum_offset_hours * (time_length - 1)` so that at least `T-1` distinct non-zero grid points exist. 0 = mode not in use. At init the wrapper validates this bound and raises immediately on misconfiguration rather than failing inside a DataLoader worker.

## Variable-dtime temporal conditioning

Each training sample is a short *sequence* of frames, and the gap between frames
isn't fixed — it can be 1 hour or several days. For the model to make sense of a
sequence it has to *know* those gaps. The four mechanisms below feed that timing
into the network at increasing levels of detail; the last one (per-frame adaGN) is
what the bundled models use.

Four mechanisms together expose inter-frame time gaps to the network at different levels of granularity:

| # | Mechanism | Signal | Where injected | Reaches every resblock? |
|---|-----------|--------|----------------|------------------------|
| 1 | Sinusoidal condition channels | Per-frame cumulative offset (hours from frame 0) | Channel-concatenated with noised input; flows through encoder as features | Indirectly — dilutes as features mix through the conv stack |
| 2 | Temporal-attention bias | Pairwise frame delta (hours) per query–key pair | Added to QK attention logits before softmax | Only at `temporal_attn_resolutions` (e.g. 16×16, 32×32) |
| 3 | Global span label (`span_label_channels`) | Total window span scalar (lossy summary) | `map_label` → added to noise embedding → adaGN in every resblock | Yes, but carries only one number for the whole window |
| 4 | Per-frame adaGN (`use_per_frame_adagn`) | Per-frame cumulative offset (hours from frame 0) | Projected into `emb_channels` and added to the noise embedding per frame → adaGN scale/shift in every resblock | **Yes — each frame gets its own scale/shift at every resolution** |

Mechanisms 1 and 2 are always active when `temporal_offset_channels > 0` and `time_length > 1` respectively. Mechanism 3 is opt-in (`span_label_channels: 0` by default). Mechanism 4 is opt-in (`use_per_frame_adagn: false` by default) and supersedes mechanism 3 for new experiments — it delivers the same global-scale context and per-frame context in a single richer signal.

### 1. Sinusoidal condition channels (`temporal_offset_channels`)

For each sample the dataset computes `offsets_hours[t] = (total_seconds[t] - total_seconds[0]) / 3600` using the actual per-frame wall-clock timestamps (not the config's `llc_dtime`).  These are encoded as `temporal_offset_channels` sinusoidal features and concatenated to the spatial condition tensor — so every UNet layer, at every resolution, sees the real frame spacing.

### 2. Continuous temporal-attention bias

`TemporalAttention` blocks now accept `time_offsets` (B, T) in addition to features.  For each query–key pair `(q, k)` the actual time delta `offsets[k] - offsets[q]` (hours) is encoded with a 16-dim sin/cos basis (log-spaced periods 1–1000 h) and projected to a per-head scalar bias that is added to the attention logits before softmax.  The projection is initialised to zero, so training starts from the same state as the prior discrete embedding and diverges only as the bias learns to distinguish time scales.

This replaces the old discrete `nn.Embedding(2*T-1, num_heads)` lookup (which mapped frame *index* differences, not actual hours) with a continuous function of the real time delta — allowing the same weights to handle dtime=6 and dtime=48 without blending their representations.

### 3. Global window-span label (opt-in)

The first two mechanisms give the model *per-frame* and *per-pair* time information, but neither cleanly signals the **overall** scale of a sample — "this entire window is a 12 h intra-cycle burst" vs "this entire window spans 30 days." `span_label_channels > 0` adds that signal.

For each sample, `span_hours = max(offsets_hours) − min(offsets_hours)` is compressed via `log1p(span) / log1p(span_label_max_hours)` into `[0, 1]`, then expanded to `span_label_channels` sin/cos features at log-spaced frequencies. Those features are placed in the trailing dims of `class_labels` (the leading `label_dim` positions are untouched) and flow through the existing `SongUNet.map_label` linear projection into the noise time-embedding — reaching every block without bloating the per-pixel condition tensor. Because `label_dropout` also zeros this portion, classifier-free guidance on span is available at inference.

Defaults are off (`span_label_channels: 0`) so existing checkpoints are unaffected; enabling this field starts a new training run (the `map_label` weight shape changes). The companion experiment `config/experiment_nonuniform_offsets_spanlabel.yaml` turns it on together with non-uniform offset sampling.

### 4. Per-frame adaGN (`use_per_frame_adagn`)

Mechanisms 1–3 all operate outside the residual blocks: sinusoidal condition channels are channel-concatenated at the input and dilute as features mix; the attention bias only reaches the attention resolutions; the span label is a lossy scalar. `use_per_frame_adagn=true` fixes the core gap — adaGN itself carries per-frame timing into **every** residual block.

For each batch element, the `T` cumulative time offsets are individually encoded with a `FourierEmbedding` and projected to `emb_channels`. The result (shape `(B, T, emb_channels)`) is added to the broadcasted global noise embedding to produce a per-frame embedding. Inside `UNetBlock.run_forward`, when the embedding is 3-D the `affine` projection produces `(B, out_channels*2, T, 1)` rather than `(B, out_channels*2, 1, 1)`, so the adaGN scale/shift varies over frames but is still shared across spatial pixels within a frame.

The projection is initialised to zero so training starts from the same state as `use_per_frame_adagn=false`; the network learns the per-frame correction incrementally. Combined with `temporal_attn_resolutions: [16, 32]` (attention at 32×32 in addition to 16×16), this gives every resolution in the network access to the actual inter-frame time gaps. See `config/experiment_perframe_adagn.yaml`.

## Single-job runs

Inside the Singularity container (or any env with torch):

```bash
# Default config — synthetic data, no dataset required
python examples/train/train_ocean_diffusion.py

# Real llc4320 data (set data_dir/patch_coords_path, or OBOTTLE_DATA_DIR/
# OBOTTLE_PATCH_COORDS; each experiment config already sets dataset=llc4320)
python examples/train/train_ocean_diffusion.py dataset=llc4320

# Multi-GPU
torchrun --nproc_per_node=4 examples/train/train_ocean_diffusion.py

# Smoke test (dummy data, two steps)
python examples/train/train_ocean_diffusion.py dataset=dummy num_steps=2
```

Single SLURM job (no chaining):

```bash
sbatch examples/train/train_ocean_diffusion.sh
```

## Chained SLURM jobs

`submit_chain.sh` submits N sbatch jobs with `--dependency=afterany`. Between
legs, each job writes the path of its latest checkpoint to a **pointer file**;
the next job reads that file and resumes from it. The pointer-file path is the
4th positional argument, and **must be unique per concurrent chain** —
otherwise two chains will read and overwrite the same file and resume from each
other's checkpoints.

```
bash examples/train/submit_chain.sh [N_JOBS] [RESUME_FROM] [EXTRA_ARGS] [POINTER_FILE]
```

- `N_JOBS` — number of jobs to chain (default 5).
- `RESUME_FROM` — checkpoint path for job 1; leave `""` to start from scratch.
- `EXTRA_ARGS` — verbatim OmegaConf overrides (e.g. `"config=… lr=1e-4"`). Paths
  here (like `config=config/…`) resolve against `examples/train/`, the directory
  the job runs in.
- `POINTER_FILE` — per-chain pointer file. Relative paths are resolved against `examples/train/` (the script's own directory). Default: `outputs/latest_checkpoint.txt`.

> **Note on the example configs below.** The chaining mechanics are general, but
> several configs used in the examples that follow — `experiment_inverse_dtime*`,
> `experiment_uniform_dtime*`, `experiment_dtime12_*`, and the `*_span504` branch —
> come from the original research project and are **not shipped** in this trimmed
> repo. They still illustrate the workflow; just substitute a config that exists
> (see `examples/train/config/`, e.g. the `experiment_perframe_adagn_*` set).

### Single chain

```bash
# 5 jobs, train from scratch, default config
bash examples/train/submit_chain.sh 5

# 3 jobs resuming an existing checkpoint
bash examples/train/submit_chain.sh 3 \
    /path/to/outputs/.../checkpoints/checkpoint_step40000.pt
```

### Two concurrent chains (the dtime ablation)

These run the inverse-dtime vs uniform-dtime A/B in parallel without colliding
on outputs, pointer files, or wandb runs:

```bash
bash examples/train/submit_chain.sh 5 "" \
    "config=config/experiment_inverse_dtime.yaml" \
    outputs/pointers/inverse_dtime.txt

bash examples/train/submit_chain.sh 5 "" \
    "config=config/experiment_uniform_dtime.yaml" \
    outputs/pointers/uniform_dtime.txt
```

What each piece does:

- Both configs set `seed: 42` so the patch order and `mid_t` draws match
  step-for-step; the only difference is which `dtime` is sampled at each step.
- `experiment_name` is set in each config (`inverse_dtime` / `uniform_dtime`),
  so output dirs become `outputs/<timestamp>_inverse_dtime/` and
  `outputs/<timestamp>_uniform_dtime/` — distinct even if the chains start in
  the same second.
- `wandb_name` is set per-config so the runs are distinguishable in the W&B UI.
- The 4th arg gives each chain its own pointer file under `outputs/pointers/`,
  so chain B's job 2 resumes from chain B's last checkpoint, not chain A's.

### Wider stride range ([1, 6, 12, 24, 48])

A second paired ablation broadens the stride set to
`llc_dtime_choices=[1, 6, 12, 24, 48]`. With `dtime=1` in the set, the default
`1/dtime` weighting would put ~76 % of samples on dtime=1 and starve the long
strides. The `_wide` inverse variant therefore uses explicit `1/sqrt(dtime)`
weights (~`[48, 20, 14, 10, 7] %`), which still favors short strides without
letting any stride drop below ~7 %. The uniform `_wide` control stays at
equal weights (20 % each).

```bash
bash examples/train/submit_chain.sh 5 "" \
    "config=config/experiment_inverse_dtime_wide.yaml" \
    outputs/pointers/inverse_dtime_wide.txt

bash examples/train/submit_chain.sh 5 "" \
    "config=config/experiment_uniform_dtime_wide.yaml" \
    outputs/pointers/uniform_dtime_wide.txt
```

### Extending a finished chain

```bash
bash examples/train/submit_chain.sh 5 \
    "$(cat examples/train/outputs/pointers/uniform_dtime.txt)" \
    "config=config/experiment_uniform_dtime.yaml" \
    outputs/pointers/uniform_dtime.txt
```

### Warm-start branch: widen the window-span cap (336 h → 504 h)

`experiment_perframe_adagn_11step_mindtime1hr_sshonly_span504.yaml` continues the
SSH-only T=11 run on a longer non-uniform window span (504 h / 21 days instead of
336 h / 14 days). Because `nonuniform_max_span_hours` only feeds the data sampler
— not `build_model` — the architecture is identical and the parent's checkpoint
loads under `strict=True`. The per-frame temporal-offset conditioning is a fixed
sinusoidal encoding normalised by a hard-coded 720 h (`utils.sinusoidal_time_encoding`),
not by the span cap, so 336 h and 504 h offsets share one encoding scale and 504 h
stays inside the encoder's non-aliased band; the weights transfer and only the
learned dynamics over the new 14–21 day spans need to adapt.

Because the parent run is itself trained as a **live concurrent chain**, the branch
is fully decoupled by **copying** a complete, immutable numbered checkpoint into the
branch's own `checkpoints/` dir and warm-starting from that local copy — never
reading from (or writing into) the live parent directory. Copy a *numbered*
checkpoint, not `checkpoint_latest.pt`: the live job rewrites `checkpoint_latest.pt`
in place (the pointer is even written *before* that copy precisely because it can be
torn mid-write), whereas `checkpoint_step*.pt` files are never rewritten once saved.

```bash
D=examples/train/outputs/2026-05-26_experiment_perframe_adagn_11step_mindtime1hr_sshonly_span504
mkdir -p "$D/checkpoints"
cp examples/train/outputs/2026-05-13_19-54-34_experiment_perframe_adagn_11step_mindtime1hr_sshonly/checkpoints/checkpoint_step140000.pt \
   "$D/checkpoints/"
bash examples/train/submit_chain.sh 5 \
    "$D/checkpoints/checkpoint_step140000.pt" \
    "config=config/experiment_perframe_adagn_11step_mindtime1hr_sshonly_span504.yaml" \
    outputs/pointers/perframe_adagn_11step_mindtime1hr_sshonly_span504.txt
```

The 2nd arg warm-starts leg 1 from the local copy; legs 2..N auto-resume from this
branch's own pointer file (4th arg). The config pins `output_dir` to that same
folder — note the `<timestamp>_<experiment_name>` basename: this keeps the dir in
the naming convention the SLURM fallback-search regex (`*_<exp_name>/checkpoints/...`)
matches, so a missing-pointer leg resumes from this branch's own checkpoint and can
never fall through to the global search and grab the concurrently-running parent's
`checkpoint_latest.pt`. A new `experiment_name` / `wandb_name` starts a fresh W&B
run instead of inheriting the parent's id.

### Fixed-stride baselines (vs the non-uniform flagship)

`experiment_perframe_adagn_11step_fixed{1,6,12,24}hr_sshonly.yaml` are four
fixed-discretization controls for the non-uniform / time-varying flagship run
(`experiment_perframe_adagn_11step_mindtime1hr_sshonly_span504`). Each is
**byte-for-byte identical in architecture** (SSH-only, T=11, `model_channels=96`,
`temporal_offset_channels=32`, per-frame adaGN, `temporal_attn_resolutions=[16, 32]`):
the *only* change is the frame scheduler. Instead of drawing non-uniform per-frame
offsets, each baseline sets `time_sampling_mode: uniform_stride` with a
**single-element** `llc_dtime_choices`, so every sample's 11 frames are equally
spaced at one fixed stride:

| Config | stride | window span (= stride × 10) |
|--------|-------:|----------------------------:|
| `…_fixed1hr_sshonly`  |  1 h |  10 h |
| `…_fixed6hr_sshonly`  |  6 h |  60 h |
| `…_fixed12hr_sshonly` | 12 h | 120 h |
| `…_fixed24hr_sshonly` | 24 h | 240 h |

All four are trained **from scratch** (no warm-start, so the comparison isn't
contaminated by the flagship's pretraining) and pinned to `num_steps: 140000` to
match the flagship parent's budget. The LR schedule is linear-warmup → constant
(independent of `num_steps`), so the cap only sets where training stops; it does
not alter the LR trajectory relative to the flagship. `num_steps` also makes the
chain **self-terminating** at exactly 140k — any trailing legs past the cap resume,
find an empty step range, re-save, and exit immediately.

Launch as four concurrent chains, each with its own pointer file. 10 legs comfortably
covers ~140k steps from scratch at ~20k steps/day-leg:

```bash
for STRIDE in 1 6 12 24; do
  NAME="experiment_perframe_adagn_11step_fixed${STRIDE}hr_sshonly"
  bash examples/train/submit_chain.sh 10 "" \
      "config=config/${NAME}.yaml" \
      "outputs/pointers/${NAME}.txt"
done
```

Each baseline gets a unique `experiment_name` (so its output dir is
`outputs/<timestamp>_<name>/`, distinct even if the chains start the same second)
and a unique pointer file (4th arg) — the two isolation requirements for concurrent
chains.

### ConFIG ablation (dtime=12 baseline vs conflict-free)

```bash
bash examples/train/submit_chain.sh 5 "" \
    "config=config/experiment_dtime12_conflict_free.yaml" \
    outputs/pointers/dtime12_conflict_free.txt

bash examples/train/submit_chain.sh 5 "" \
    "config=config/experiment_dtime12_baseline.yaml" \
    outputs/pointers/dtime12_baseline.txt
```

### Graceful shutdown (stop-file mechanism)

Apptainer/Singularity intercepts SIGUSR1 and tears down the container before
Python's in-process signal handler can fire.  As a workaround,
`train_ocean_diffusion.sh` creates a **stop file** (`outputs/stop_$SLURM_JOB_ID`)
when it receives USR1 or SIGTERM.  Python checks for this file every `log_every`
steps and, when found, saves a checkpoint + pointer file and exits cleanly.

This is transparent — no user action required.  If you need to manually trigger
a graceful stop for a running job, create the stop file yourself:

```bash
touch examples/train/outputs/stop_<SLURM_JOB_ID>
```

The job will save a checkpoint within `log_every` training steps and exit.

## Outputs

Each run creates:

```
outputs/<timestamp>_<experiment_name>/
├── checkpoints/
│   ├── checkpoint_step20000.pt
│   ├── checkpoint_step40000.pt
│   ├── checkpoint_latest.pt          # always points at the most recent step
│   └── checkpoint_step…_preempt.pt   # written on SIGUSR1/SIGTERM or stop-file
└── samples/                          # rank-0 sample visualisations (if enabled)
```

The chain pointer file (`outputs/pointers/<name>.txt`) holds a single line: the
absolute path of the latest checkpoint to resume from.  The pointer is updated
both during **periodic checkpoints** (every `checkpoint_every` steps) and on
graceful shutdown, so it stays current even if preemption signals don't reach
Python.

### Fallback checkpoint search

If the pointer file is missing when a chained job starts (leg 2+), the SLURM
script falls back to searching `outputs/` for the most recent
`checkpoint_latest.pt`.  This search is **scoped by experiment name**: it first
looks only in directories whose name ends with `_<experiment_name>` (extracted
from the config YAML), so concurrent chains cannot accidentally resume from each
other's checkpoints.  A global (unscoped) search runs only if the scoped search
finds nothing.

## Posterior inference (score-based DA)

Trained checkpoints are consumed by the `ocean_inference` package
(`src/ocean_inference/`), which wraps `EDMPrecond(SongUNet)` as an
`azula.Denoiser` and runs MMPS-guided posterior sampling against OSSE
observations. For runnable examples see the `sda_*` notebooks in
`examples/notebooks/` and the ready-to-go `sda_starter_bundle/` (its `README.md`
explains the weights, example tiles, and observation masks).

## Reproducibility notes

- Setting `seed` makes the data pipeline (patch order, `mid_t` draws, `dtime`
  draws, label dropout) deterministic. The model forward/backward is **not**
  bitwise deterministic on GPU unless you also enable
  `torch.use_deterministic_algorithms(True)` and the corresponding cuBLAS
  env flags — that's a noticeable slowdown and is left off by default.
- Resuming from a checkpoint does **not** restore RNG state. A resumed run
  starts a fresh draw sequence at `start_step + 1`.