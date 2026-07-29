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
# submit_chain.sh — submit N sequential training jobs using SLURM dependencies.
#
# All N jobs are submitted immediately.  Each waits on the previous via
# --dependency=afterok, so they run one at a time and the chain stops
# automatically if any job fails or is cancelled.
#
# Checkpoint hand-off:
#   Each job writes the path of its final checkpoint to
#     examples/train/outputs/latest_checkpoint.txt
#   The SLURM batch script reads this file at startup and injects
#   resume_from=<path> into EXTRA_ARGS so Python resumes seamlessly.
#
# Usage:
#   bash submit_chain.sh [N_JOBS] [RESUME_FROM] [EXTRA_ARGS] [POINTER_FILE]
#
#   N_JOBS       Number of jobs to chain (default: 5).
#   RESUME_FROM  Path to a checkpoint for job 1 to start from.  Leave empty
#                to train from scratch.  Jobs 2..N auto-resume via the pointer
#                file written by the previous job.
#   EXTRA_ARGS   Extra OmegaConf overrides forwarded verbatim to Python,
#                e.g. "lr=1e-4 batch_size=120"
#   POINTER_FILE Path to the per-chain pointer file Python writes at the end
#                of every leg.  Default: outputs/latest_checkpoint.txt.
#                **Set this to a unique path per chain when running two or
#                more chains concurrently — otherwise both chains will read
#                and overwrite the same pointer and resume from the wrong
#                checkpoint.**
#
# Examples:
#   # 5 jobs, train from scratch
#   bash submit_chain.sh 5
#
#   # 3 more jobs resuming an existing checkpoint
#   bash submit_chain.sh 3 /path/to/outputs/.../checkpoints/checkpoint_step40000.pt
#
#   # 4 jobs with extra overrides
#   bash submit_chain.sh 4 "" "model_channels=128 batch_size=120"
#
#   # Two concurrent chains with isolated pointer files
#   bash submit_chain.sh 5 "" "config=config/experiment_fixedstride_base.yaml" \
#       outputs/pointers/fixedstride_base.txt
#   bash submit_chain.sh 5 "" "config=config/experiment_nonuniform_offsets_spanlabel.yaml" \
#       outputs/pointers/nonuniform_offsets_spanlabel.txt

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SLURM_SCRIPT="${SCRIPT_DIR}/train_ocean_diffusion.sh"

N_JOBS="${1:-5}"
RESUME_FROM="${2:-}"
EXTRA_ARGS="${3:-}"
POINTER_FILE="${4:-${SCRIPT_DIR}/outputs/latest_checkpoint.txt}"

# Resolve to an absolute path so the SLURM batch script (which runs from a
# different cwd inside the container) sees the same file.
case "$POINTER_FILE" in
    /*) ;;  # already absolute
    *)  POINTER_FILE="${SCRIPT_DIR}/${POINTER_FILE}" ;;
esac
mkdir -p "$(dirname "$POINTER_FILE")"

if [[ ! -f "$SLURM_SCRIPT" ]]; then
    echo "ERROR: SLURM script not found: $SLURM_SCRIPT" >&2
    exit 1
fi

echo "Submitting chain of ${N_JOBS} job(s)"
echo "  Script         : $SLURM_SCRIPT"
echo "  Pointer file   : $POINTER_FILE"
[[ -n "$RESUME_FROM" ]] && echo "  Resume (job 1) : $RESUME_FROM"
[[ -n "$EXTRA_ARGS"  ]] && echo "  Extra args     : $EXTRA_ARGS"
echo ""

PREV_JOB_ID=""

for i in $(seq 1 "$N_JOBS"); do

    # ── Build EXTRA_ARGS for this leg ─────────────────────────────────────
    # Job 1: optionally inject an explicit resume_from supplied by the user.
    # Jobs 2..N: the SLURM batch script reads CHECKPOINT_POINTER at runtime
    #            and prepends resume_from=<path> before calling Python.
    LEG_EXTRA="${EXTRA_ARGS}"
    if [[ $i -eq 1 && -n "$RESUME_FROM" ]]; then
        LEG_EXTRA="${LEG_EXTRA} resume_from=${RESUME_FROM}"
    fi
    LEG_EXTRA="$(echo "$LEG_EXTRA" | xargs)"  # trim whitespace

    # ── Build the sbatch command ──────────────────────────────────────────
    # The batch script's own #SBATCH --output/--error are relative to the
    # submission directory; pass absolute paths so a chain launched from
    # anywhere still lands its logs in examples/train/logs/.
    mkdir -p "${SCRIPT_DIR}/logs"
    SBATCH_CMD=(sbatch
        --output="${SCRIPT_DIR}/logs/train_ocean_diffusion_%j.out"
        --error="${SCRIPT_DIR}/logs/train_ocean_diffusion_%j.err")
    if [[ -n "$PREV_JOB_ID" ]]; then
        # afterany: start the next job regardless of how the previous one ended
        # (clean exit, timeout kill, OOM, etc.).  The batch script checks the
        # pointer file and aborts if no valid checkpoint was written, so a
        # genuinely failed job (crash before any checkpoint) stops the chain.
        SBATCH_CMD+=(--dependency="afterany:${PREV_JOB_ID}" --kill-on-invalid-dep=yes)
    fi
    # Expose EXTRA_ARGS and the pointer-file path to the batch script
    SBATCH_CMD+=("--export=ALL,EXTRA_ARGS=${LEG_EXTRA},CHECKPOINT_POINTER=${POINTER_FILE},CHAIN_LEG=${i},OUTPUTS_ROOT=${SCRIPT_DIR}/outputs")
    SBATCH_CMD+=("$SLURM_SCRIPT")

    echo -n "Job ${i}/${N_JOBS}"
    [[ -n "$PREV_JOB_ID" ]] && echo -n " (depends on ${PREV_JOB_ID})"
    echo ":"
    echo "  ${SBATCH_CMD[*]}"

    SUBMIT_OUTPUT=$("${SBATCH_CMD[@]}")
    JOB_ID=$(echo "$SUBMIT_OUTPUT" | awk '{print $NF}')

    if [[ -z "$JOB_ID" || ! "$JOB_ID" =~ ^[0-9]+$ ]]; then
        echo "ERROR: sbatch did not return a numeric job ID:" >&2
        echo "  $SUBMIT_OUTPUT" >&2
        exit 1
    fi

    echo "  → submitted as job $JOB_ID"
    echo ""
    PREV_JOB_ID="$JOB_ID"
done

echo "All ${N_JOBS} job(s) submitted.  Last job ID: ${PREV_JOB_ID}"
echo ""
echo "Monitor with:"
echo "  squeue -u \$USER"
echo ""
echo "To extend the chain after it finishes, run:"
echo "  bash submit_chain.sh <N> \$(cat ${POINTER_FILE})"
