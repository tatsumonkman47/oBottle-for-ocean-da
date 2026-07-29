#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# NOTE FOR COLLABORATORS: this SLURM wrapper still encodes some site policy.
# Paths are now derived from the script's own location, and the container
# settings come from environment variables (see the block below), so in most
# cases the only things you need to change are the resource requests here:
# the partition/GPU type, --mem, --time, and your accounting group.
#
# Your account: either add a `#SBATCH --account=...` line here, or export
# SBATCH_ACCOUNT before submitting. Omitted by default so this script is not
# pinned to one institution's allocation.
#
#SBATCH --job-name="ocean-diff-train"
#
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=128GB
#SBATCH --time=1-00:00:00
#SBATCH --signal=B:USR1@120
#
# Relative to the submission directory. submit_chain.sh passes absolute paths
# so a chain works regardless of where you launch it from.
#SBATCH --output=logs/train_ocean_diffusion_%j.out
#SBATCH --error=logs/train_ocean_diffusion_%j.err

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Repo root = the directory containing pyproject.toml, two levels up from
# examples/train/. Derived, not hardcoded; override with OBOTTLE_REPO.
REPO_ROOT="${OBOTTLE_REPO:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOGDIR=${REPO_ROOT}/examples/train/logs
mkdir -p "$LOGDIR"
LOGFILE="${LOGDIR}/train_ocean_diffusion_${SLURM_LOCALID}_${SLURM_JOB_ID}_${TIMESTAMP}.log"
exec > "$LOGFILE" 2>&1

export WANDB_SILENT=true

# ── Checkpoint hand-off (jobs 2..N in a dependency chain) ────────────────────
# submit_chain.sh sets CHECKPOINT_POINTER to the path of the pointer file
# that Python writes at the end of each leg.  If resume_from is not already
# set in EXTRA_ARGS we prepend it here so the next leg picks up where the
# previous one left off.
if [[ -n "${CHECKPOINT_POINTER:-}" && -f "${CHECKPOINT_POINTER}" ]]; then
    LATEST_CKPT="$(cat "${CHECKPOINT_POINTER}")"
    if [[ -n "$LATEST_CKPT" && -f "$LATEST_CKPT" ]]; then
        # Only inject if resume_from is not already present in EXTRA_ARGS
        if [[ "${EXTRA_ARGS:-}" != *"resume_from="* ]]; then
            echo "[INFO] Resuming from pointer file: $LATEST_CKPT"
            EXTRA_ARGS="resume_from=${LATEST_CKPT} ${EXTRA_ARGS:-}"
        fi
    else
        echo "[WARN] Pointer file exists but checkpoint path is invalid: $LATEST_CKPT"
    fi
elif [[ -n "${CHECKPOINT_POINTER:-}" ]]; then
    # Pointer file missing.  For leg 1 of a fresh chain this is the normal
    # "train from scratch" case — do not search, do not abort.  Only legs 2..N
    # should treat a missing pointer as an error worth hunting a fallback for.
    if [[ "${CHAIN_LEG:-1}" -le 1 ]]; then
        echo "[INFO] Pointer file not found and CHAIN_LEG=${CHAIN_LEG:-unset}; starting fresh (no resume)."
    else
    # Try to find the latest checkpoint.  First scope the search to
    # directories whose name ends with the current experiment_name (so
    # concurrent chains don't cross-contaminate).  Fall back to a global
    # search only if the scoped search finds nothing.
    echo "[WARN] Pointer file not found: ${CHECKPOINT_POINTER}"
    # Prefer OUTPUTS_ROOT (set by submit_chain.sh); fall back to dirname(pointer)
    # only for backwards compatibility with legacy invocations.
    OUTPUTS_DIR="${OUTPUTS_ROOT:-$(dirname "${CHECKPOINT_POINTER}")}"
    FALLBACK_CKPT=""

    # Extract experiment_name from the config YAML (if present in EXTRA_ARGS)
    # so we can scope the fallback search to matching directories only.
    EXP_NAME=""
    if [[ "${EXTRA_ARGS:-}" =~ config=([^ ]+) ]]; then
        _CFG_FILE="${BASH_REMATCH[1]}"
        # Resolve relative paths against the script directory
        [[ "$_CFG_FILE" != /* ]] && _CFG_FILE="${SCRIPT_DIR}/${_CFG_FILE}"
        if [[ -f "$_CFG_FILE" ]]; then
            EXP_NAME=$(grep "^experiment_name:" "$_CFG_FILE" 2>/dev/null | awk '{print $2}' | tr -d "'" '"')
        fi
    fi

    if [[ -n "$EXP_NAME" ]]; then
        echo "[INFO] Searching for latest checkpoint scoped to experiment: ${EXP_NAME}"
        # Match directories ending in _<EXP_NAME>/ (the underscore prevents
        # "inverse_dtime" from matching "inverse_dtime_wide").
        LATEST_PT=$(find "${OUTPUTS_DIR}" -path "*_${EXP_NAME}/checkpoints/checkpoint_latest.pt" \
                    -printf "%T@ %p\n" 2>/dev/null | sort -n | tail -1 | awk '{print $2}')
        if [[ -n "$LATEST_PT" && -f "$LATEST_PT" ]]; then
            FALLBACK_CKPT="$LATEST_PT"
            echo "[INFO] Found scoped checkpoint_latest.pt: $FALLBACK_CKPT"
        fi
    fi

    # Global fallback (only if scoped search found nothing)
    if [[ -z "$FALLBACK_CKPT" ]]; then
        echo "[INFO] Searching for latest checkpoint in outputs/ (global) ..."
        # 1) Prefer any checkpoint_latest.pt in the most recent run dir
        LATEST_PT=$(find "${OUTPUTS_DIR}" -name "checkpoint_latest.pt" -printf "%T@ %p\n" 2>/dev/null \
                    | sort -n | tail -1 | awk '{print $2}')
        if [[ -n "$LATEST_PT" && -f "$LATEST_PT" ]]; then
            FALLBACK_CKPT="$LATEST_PT"
            echo "[INFO] Found checkpoint_latest.pt: $FALLBACK_CKPT"
        else
            # 2) Fall back to highest step number among checkpoint_step*.pt files
            NUMBERED_PT=$(find "${OUTPUTS_DIR}" -name "checkpoint_step*.pt" ! -name "*preempt*" \
                          -printf "%T@ %p\n" 2>/dev/null \
                          | sort -n | tail -1 | awk '{print $2}')
            if [[ -n "$NUMBERED_PT" && -f "$NUMBERED_PT" ]]; then
                FALLBACK_CKPT="$NUMBERED_PT"
                echo "[INFO] Found numbered checkpoint: $FALLBACK_CKPT"
            fi
        fi
    fi

    if [[ -n "$FALLBACK_CKPT" ]]; then
        if [[ "${EXTRA_ARGS:-}" != *"resume_from="* ]]; then
            echo "[INFO] Resuming from fallback checkpoint: $FALLBACK_CKPT"
            EXTRA_ARGS="resume_from=${FALLBACK_CKPT} ${EXTRA_ARGS:-}"
        fi
    else
        echo "[ERROR] No checkpoint found under ${OUTPUTS_DIR}. Aborting chain."
        exit 1
    fi
    fi  # end CHAIN_LEG > 1 branch
fi

# ── Locate host CA certificate bundle (path varies across RHEL/Ubuntu/etc.) ──
HOST_CA=""
for candidate in /etc/ssl/certs/ca-bundle.crt \
                 /etc/ssl/certs/ca-certificates.crt \
                 /etc/pki/tls/certs/ca-bundle.crt \
                 /etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem; do
    if [ -f "$candidate" ]; then
        HOST_CA="$candidate"
        break
    fi
done

BIND_CA=""
if [ -n "$HOST_CA" ]; then
    echo "[INFO] Binding host CA bundle: $HOST_CA"
    BIND_CA="--bind ${HOST_CA}:/etc/ssl/certs/ca-certificates.crt"
else
    echo "[WARN] No host CA bundle found — W&B will fall back to offline mode"
fi

# ── Pick a free port for torch.distributed (avoids EADDRINUSE on shared nodes) ─
# cbottle.distributed.init() uses MASTER_PORT=29500 by default, but that port
# may already be in use if the node was recently running another job.  We ask
# the OS for a free ephemeral port and export it so torch picks it up.
MASTER_PORT=$(python3 -c "
import socket
with socket.socket() as s:
    s.bind(('', 0))
    print(s.getsockname()[1])
")
export MASTER_PORT
echo "[INFO] torch.distributed MASTER_PORT=${MASTER_PORT}"

# ── Stop-file for graceful shutdown ──────────────────────────────────────────
# Apptainer/Singularity intercepts SIGUSR1 and tears down the container before
# Python can handle the signal.  As a fallback, we write a "stop file" that
# Python checks periodically.  The file lives under the outputs directory
# (shared between host and container) so both sides can see it.
STOP_FILE="${OUTPUTS_ROOT:-${SCRIPT_DIR}/outputs}/stop_${SLURM_JOB_ID:-$$}"
echo "[INFO] Stop file path: ${STOP_FILE}"

# ── Launch training inside Singularity (background so we can forward signals) ─
# SLURM delivers signals (SIGUSR1 from --signal=B:USR1@120, SIGTERM on cancel/
# timeout) to this bash script's process group, not to the Python process
# inside the container.  We run Singularity in the background and forward
# signals manually so Python receives them and can save a checkpoint cleanly.
# ── Container settings ───────────────────────────────────────────────────────
# Defaults are the NYU Greene values; override any of them by exporting the
# variable before submitting (or via --export on sbatch).  To run WITHOUT a
# container entirely — e.g. on a site where torch is provided by a module or a
# conda env — set OBOTTLE_SIF="" and the script execs python directly.
OBOTTLE_SIF="${OBOTTLE_SIF-/share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif}"
OBOTTLE_OVERLAY="${OBOTTLE_OVERLAY-/scratch/$USER/singularity_container/overlay-50G-10M.ext3:ro}"
# Sourced inside the container to put python on PATH (Greene's overlay convention).
OBOTTLE_ENV_SETUP="${OBOTTLE_ENV_SETUP-/ext3/env.sh}"

# Bind mounts: only include paths that actually exist on this host, so the
# same script works on machines without /opt/slurm, /var/run/munge, /scratch.
BINDS=""
for d in /opt/slurm /var/run/munge /scratch; do
    [ -e "$d" ] && BINDS="$BINDS --bind $d:$d"
done

# The payload is identical whether or not we wrap it in a container.
read -r -d '' INNER_CMD <<INNER
    export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
    export REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
    export CURL_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
    export PATH="/opt/slurm/bin:\$PATH"
    export MASTER_PORT=${MASTER_PORT}
    export STOP_FILE=${STOP_FILE}
    unset XLA_FLAGS
    unset CUDA_CACHE_PATH
    [ -n "${OBOTTLE_ENV_SETUP}" ] && [ -f "${OBOTTLE_ENV_SETUP}" ] && source "${OBOTTLE_ENV_SETUP}"
    cd ${REPO_ROOT}/examples/train
    python train_ocean_diffusion.py ${EXTRA_ARGS}
INNER

if [ -n "$OBOTTLE_SIF" ]; then
    OVERLAY_ARG=""
    [ -n "$OBOTTLE_OVERLAY" ] && OVERLAY_ARG="--overlay ${OBOTTLE_OVERLAY}"
    echo "[INFO] Container: $OBOTTLE_SIF"
    echo "[INFO] Binds:${BINDS:- (none)}"
    singularity exec --nv \
        $BINDS \
        $BIND_CA \
        $OVERLAY_ARG \
        "$OBOTTLE_SIF" \
        /bin/bash -c "$INNER_CMD" &
else
    echo "[INFO] OBOTTLE_SIF is empty — running directly, no container."
    /bin/bash -c "$INNER_CMD" &
fi
CHILD_PID=$!

# Forward SIGUSR1 and SIGTERM into the Singularity process tree so Python's
# signal handler fires and saves a checkpoint before the job ends.
# Also create a stop file as a fallback — Apptainer may intercept the signal
# before Python sees it, but Python polls this file every log_every steps.
forward_signal() {
    echo "[SIGNAL] Forwarding $1 to child PID $CHILD_PID"
    kill -s "$1" "$CHILD_PID" 2>/dev/null || true
    touch "${STOP_FILE}" 2>/dev/null || true
    echo "[SIGNAL] Stop file created: ${STOP_FILE}"
}
trap 'forward_signal USR1' USR1
trap 'forward_signal TERM' TERM

# Wait loop: `wait` returns immediately when interrupted by a trapped signal,
# so we loop until the child is actually gone.
while kill -0 "$CHILD_PID" 2>/dev/null; do
    wait "$CHILD_PID"
done
wait "$CHILD_PID"
EXIT_CODE=$?
rm -f "${STOP_FILE}" 2>/dev/null || true
exit $EXIT_CODE