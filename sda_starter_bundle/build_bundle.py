# SPDX-License-Identifier: Apache-2.0
"""Assemble a small, portable SDA starter bundle.

**This script is for whoever maintains the published bundle.** If you only want
to *use* the bundle, download it (see README.md) — you do not need to run this.

It reads trained checkpoints out of a training-outputs tree and strips them to
EMA weights, so it must run somewhere that tree and the training data are
visible. All source locations are arguments or environment variables; nothing
is hardcoded to one filesystem.

    python build_bundle.py \
        --ckpt-root  /path/to/training/outputs \
        --mask-dir   /path/to/example_masks \
        --model name=<experiment_dir_under_ckpt_root> [--model ...]

Equivalent env vars: ``OBOTTLE_CKPT_ROOT``, ``OBOTTLE_MASK_DIR``,
``OBOTTLE_CLIMATOLOGY`` (climatology defaults to the copy packaged with
``cbottle``). Run ``--help`` for the full list.

Inside a container, e.g. NYU Greene:

    singularity exec --overlay <overlay>:ro <sif> /bin/bash -c \
        'source /ext3/env.sh; export PYTHONPATH=<repo>/src:$PYTHONPATH; \
         python build_bundle.py --ckpt-root ... --mask-dir ...'

Produces ``<repo>/sda_starter_bundle/`` with:
  checkpoints/     EMA-only {config, ema_state_dict} — ~1/3 the training file
  masks/           SWOT swath + ACSPO cloud OSSE masks
  climatology/     SST daily climatology (for de-seasonalising SST)
  example_patches/ a few network-ready truth patches per model
  README.md, MANIFEST.txt
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys

import torch
from omegaconf import OmegaConf

# Repo root = two levels up from this file (sda_starter_bundle/build_bundle.py).
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Default models: friendly name -> experiment dir under --ckpt-root (each is
# read from its checkpoint_latest.pt).  Override entirely with --model flags.
# See README "Other trained models available" for the wider menu.
DEFAULT_MODELS = {
    "perframe_adagn_11step_mindtime1hr_joint": "2026-05-07_07-53-52_experiment_perframe_adagn_11step_mindtime1hr",
    "perframe_adagn_11step_mindtime1hr_sshonly": "2026-05-13_19-54-34_experiment_perframe_adagn_11step_mindtime1hr_sshonly",
}
DEFAULT_PATCH_INDICES = [42, 137, 271]  # spread across the tile catalogue
MASK_FILES = ("SWOT_science_6step.nc", "ACSPO_science_6step.nc")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--ckpt-root",
        default=os.environ.get("OBOTTLE_CKPT_ROOT"),
        help="Training outputs tree containing <experiment_dir>/checkpoints/"
        "checkpoint_latest.pt. Env: OBOTTLE_CKPT_ROOT",
    )
    p.add_argument(
        "--mask-dir",
        default=os.environ.get("OBOTTLE_MASK_DIR"),
        help=f"Directory holding the OSSE masks {MASK_FILES}. "
        "Env: OBOTTLE_MASK_DIR",
    )
    p.add_argument(
        "--climatology",
        default=None,
        help="SST daily climatology NetCDF. Defaults to the copy packaged "
        "with cbottle. Env: OBOTTLE_CLIMATOLOGY",
    )
    p.add_argument(
        "--out",
        default=os.path.join(REPO, "sda_starter_bundle"),
        help="Bundle output directory (default: <repo>/sda_starter_bundle)",
    )
    p.add_argument(
        "--model",
        action="append",
        metavar="NAME=EXPERIMENT_DIR",
        help="Model to include, repeatable. Omit to use the default set: "
        + ", ".join(DEFAULT_MODELS),
    )
    p.add_argument(
        "--patch-indices",
        type=int,
        nargs="+",
        default=DEFAULT_PATCH_INDICES,
        help="Tile indices to extract as example patches "
        f"(default: {DEFAULT_PATCH_INDICES})",
    )
    args = p.parse_args(argv)

    missing = [f"--{n.replace('_', '-')}" for n in ("ckpt_root", "mask_dir")
               if not getattr(args, n)]
    if missing:
        p.error(
            f"missing required source path(s): {', '.join(missing)}\n"
            "These point at your trained-model outputs and OSSE mask "
            "directory; there is no portable default. Pass them as flags or "
            "set OBOTTLE_CKPT_ROOT / OBOTTLE_MASK_DIR."
        )

    if args.model:
        models = {}
        for entry in args.model:
            if "=" not in entry:
                p.error(f"--model expects NAME=EXPERIMENT_DIR, got {entry!r}")
            name, _, expdir = entry.partition("=")
            models[name] = expdir
        args.models = models
    else:
        args.models = dict(DEFAULT_MODELS)
    return args

# Config fields surfaced into model_metadata.json (values, not just keys).
META_KEYS = [
    "experiment_name", "model_channels", "channel_mult", "num_blocks",
    "attn_resolutions", "temporal_attn_resolutions", "H", "W", "time_length",
    "num_channels", "label_dim", "span_label_channels", "temporal_offset_channels",
    "calendar_embed_channels", "use_per_frame_adagn", "time_sampling_mode",
    "random_time_sampling", "llc_dtime", "llc_dtime_choices",
    "nonuniform_minimum_offset_hours", "nonuniform_max_span_hours", "dropout",
    "ema_decay", "lr", "batch_size", "sigma_data", "sigma_min", "sigma_max",
    "noise_distribution", "num_steps", "seed",
]
_FIELD_SHORT = {
    "FULL_PACIFIC_zarr_llc4320_SSH_minus_300km_filtered_fullt": "SSH",
    "FULL_PACIFIC_zarr_llc4320_SST_tiles_4km_unfiltered_fullt": "SST",
    "FULL_PACIFIC_zarr_llc4320_U_tiles_4km_unfiltered_fullt": "U",
    "FULL_PACIFIC_zarr_llc4320_V_tiles_4km_unfiltered_fullt": "V",
}

manifest: list[str] = []
metadata: dict = {}


def mb(path: str) -> float:
    return os.path.getsize(path) / 1e6


def _short(fields) -> list[str]:
    return [_FIELD_SHORT.get(f, f) for f in fields]


def _cleanup_stale(out: str, models: dict) -> None:
    """Remove checkpoints / patch dirs for models no longer requested."""
    keep = set(models)
    ck_dir = os.path.join(out, "checkpoints")
    if os.path.isdir(ck_dir):
        for fn in os.listdir(ck_dir):
            if fn.endswith(".pt") and fn[:-3] not in keep:
                os.remove(os.path.join(ck_dir, fn))
                print(f"[cleanup] removed stale checkpoints/{fn}")
    pat_dir = os.path.join(out, "example_patches")
    if os.path.isdir(pat_dir):
        for d in os.listdir(pat_dir):
            if d not in keep and os.path.isdir(os.path.join(pat_dir, d)):
                shutil.rmtree(os.path.join(pat_dir, d))
                print(f"[cleanup] removed stale example_patches/{d}/")


def main(argv=None) -> None:
    args = parse_args(argv)
    OUT, MASK_DIR, CKPT_ROOT = args.out, args.mask_dir, args.ckpt_root
    MODELS, PATCH_INDICES = args.models, args.patch_indices

    # Resolve the climatology through the shared resolver so the bundle ships
    # the same file the training loader reads.
    sys.path.insert(0, os.path.join(REPO, "src"))
    from cbottle.ocean_datasets.paths import resolve_climatology_path

    CLIM_SRC = resolve_climatology_path(args.climatology)

    for d, label in ((CKPT_ROOT, "--ckpt-root"), (MASK_DIR, "--mask-dir")):
        if not os.path.isdir(d):
            raise SystemExit(f"error: {label} does not exist: {d!r}")

    print(f"[cfg] ckpt-root   {CKPT_ROOT}")
    print(f"[cfg] mask-dir    {MASK_DIR}")
    print(f"[cfg] climatology {CLIM_SRC}")
    print(f"[cfg] out         {OUT}")
    print(f"[cfg] models      {', '.join(MODELS)}")

    for sub in ("checkpoints", "masks", "climatology", "example_patches"):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)
    _cleanup_stale(OUT, MODELS)

    # ── Masks ────────────────────────────────────────────────────────────────
    for fn in MASK_FILES:
        dst = os.path.join(OUT, "masks", fn)
        shutil.copy2(os.path.join(MASK_DIR, fn), dst)
        manifest.append(f"masks/{fn}\t{mb(dst):.2f} MB")

    # ── SST climatology ──────────────────────────────────────────────────────
    dst = os.path.join(OUT, "climatology", os.path.basename(CLIM_SRC))
    shutil.copy2(CLIM_SRC, dst)
    manifest.append(f"climatology/{os.path.basename(CLIM_SRC)}\t{mb(dst):.2f} MB")

    # ── Per model: strip checkpoint + extract patches ────────────────────────
    from ocean_diffusion.datasets import LLC4320Adapter

    for name, expdir in MODELS.items():
        src = os.path.join(CKPT_ROOT, expdir, "checkpoints", "checkpoint_latest.pt")
        if not os.path.isfile(src):
            print(f"[SKIP] missing checkpoint: {src}")
            continue

        ck = torch.load(src, map_location="cpu", weights_only=False)
        cfg = OmegaConf.create(ck["config"])

        # 0) Record metadata / hyperparameters
        meta = {"checkpoint_step": int(ck.get("step", -1))}
        for k in META_KEYS:
            v = cfg.get(k, None)
            try:
                v = OmegaConf.to_object(v) if OmegaConf.is_config(v) else v
            except Exception:  # noqa: BLE001
                pass
            meta[k] = v
        meta["infields"] = _short(list(cfg.infields))
        meta["outfields"] = _short(list(cfg.outfields))
        meta["source_experiment_dir"] = expdir
        metadata[name] = meta

        # 1) EMA-only checkpoint (what ocean_inference.checkpoint.load_checkpoint reads);
        #    keep `step` too so the training snapshot is self-describing.
        mini = {
            "step": int(ck.get("step", -1)),
            "config": ck["config"],
            "ema_state_dict": ck["ema_state_dict"],
        }
        ckpt_dst = os.path.join(OUT, "checkpoints", f"{name}.pt")
        torch.save(mini, ckpt_dst)
        print(
            f"[ckpt] {name}: {mb(src):.0f} MB training file -> "
            f"{mb(ckpt_dst):.0f} MB EMA-only"
        )
        manifest.append(
            f"checkpoints/{name}.pt\t{mb(ckpt_dst):.1f} MB\t"
            f"(from {mb(src):.0f} MB training ckpt; outfields="
            f"{list(cfg.outfields)}, T={cfg.time_length})"
        )

        # 2) A few network-ready truth patches from this model's own adapter
        pdir = os.path.join(OUT, "example_patches", name)
        os.makedirs(pdir, exist_ok=True)
        try:
            ds = LLC4320Adapter(cfg)
            n = len(ds)
            for i in PATCH_INDICES:
                idx = i % n
                sample = ds[idx]
                # Detach + cpu for a clean, portable payload
                payload = {
                    k: (v.detach().cpu() if torch.is_tensor(v) else v)
                    for k, v in sample.items()
                }
                payload["_meta"] = {
                    "model": name,
                    "tile_index": idx,
                    "outfields": list(cfg.outfields),
                    "H": int(cfg.H),
                    "W": int(cfg.W),
                    "time_length": int(cfg.time_length),
                }
                pdst = os.path.join(pdir, f"patch_{idx:03d}.pt")
                torch.save(payload, pdst)
                manifest.append(
                    f"example_patches/{name}/patch_{idx:03d}.pt\t"
                    f"{mb(pdst):.2f} MB\ttarget{tuple(sample['target'].shape)}"
                )
            print(f"[patches] {name}: wrote {len(PATCH_INDICES)} patches (len(ds)={n})")
        except Exception as e:  # noqa: BLE001 - report and continue
            print(f"[patches] {name}: FAILED to extract ({type(e).__name__}: {e})")
            manifest.append(f"example_patches/{name}/\tFAILED: {e}")

    import json

    with open(os.path.join(OUT, "model_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    with open(os.path.join(OUT, "MANIFEST.txt"), "w") as f:
        f.write("\n".join(manifest) + "\n")

    total = 0
    for root, _, files in os.walk(OUT):
        for fn in files:
            total += os.path.getsize(os.path.join(root, fn))
    print(f"\nBundle total: {total/1e6:.1f} MB at {OUT}")


if __name__ == "__main__":
    main()
