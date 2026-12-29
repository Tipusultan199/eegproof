#!/usr/bin/env bash
#SBATCH --job-name=eegproof
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
# If your cluster needs them, remove one "#" from these lines and fill them in:
##SBATCH --partition=gpu
##SBATCH --account=your_account
#
# The whole study: fetch the recordings, train the reader without and with labels, BrainCodes, the points cards, all tests, the attacks,
# statistics and figures, and results_<name>.zip in this folder. Finished parts are skipped when it is started again.
# It begins with a test of all steps on a few recordings, so that a problem shows after minutes and not after hours.
#
#   sbatch hpc/run.sbatch                                 on a SLURM cluster
#   CONFIG=configs/quick.yaml sbatch hpc/run.sbatch       only the test with a few recordings
#   bash hpc/run_here.sh                                  on a machine you are already logged in to
# One { ... } block: bash reads all of it first, so replacing this file cannot change a run that has started.
{
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [ ! -f configs/main.yaml ]; then echo "Start this from the project folder."; exit 1; fi
mkdir -p logs
unset PYTHONPATH
CONFIG=${CONFIG:-configs/main.yaml}
# one thread per process for the numerical libraries: the stages start their own processes
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1
export MPLCONFIGDIR=${MPLCONFIGDIR:-$PWD/cache/matplotlib}
mkdir -p "$MPLCONFIGDIR"

echo "$CONFIG on $(hostname) at $(date), GPU ${CUDA_VISIBLE_DEVICES:-any}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,driver_version --format=csv || true
.venv/bin/eegproof check
if [ "$CONFIG" = configs/main.yaml ] && [ ! -f results_quick.zip ]; then
    echo
    echo "==== First a test of all steps with a few recordings, about half an hour. Its numbers mean nothing. ===="
    .venv/bin/eegproof run -c configs/quick.yaml
    echo
    echo "==== The test went through. Now the study. ===="
fi
# If it stops with an error, it starts again by itself, up to two times: the cause may be gone, and finished parts are kept.
for TRY in 1 2 3; do
    if .venv/bin/eegproof run -c "$CONFIG" ${EXTRA:-}; then echo "finished at $(date)"; exit; fi
    echo "==== stopped with an error at $(date), attempt $TRY of 3 ===="
    [ $TRY = 3 ] || sleep "${PAUSE:-60}"
done
exit 1
}
