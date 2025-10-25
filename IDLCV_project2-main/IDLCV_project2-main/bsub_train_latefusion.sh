#!/bin/bash
#BSUB -q c02516
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -J ucf_latefusion
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=20GB]"
#BSUB -W 08:00

# IMPORTANT: use ABSOLUTE paths in BSUB -o/-e
# Change the /zhome/... path if your account/home differs
#BSUB -o /zhome/e5/4/223819/IDLCV_project2/logs/latefusion.%J.out
#BSUB -e /zhome/e5/4/223819/IDLCV_project2/logs/latefusion.%J.err

PROJECT_DIR=/zhome/e5/4/223819/IDLCV_project2
DATA_ROOT=${PROJECT_DIR}/ufc10   # absolute dataset path
SAVE_DIR=${PROJECT_DIR}/checkpoints
LOG_DIR=${PROJECT_DIR}/logs
VENV=${PROJECT_DIR}/venv

# Ensure dirs exist BEFORE job starts (best to run this also once locally)
mkdir -p "${LOG_DIR}" "${SAVE_DIR}"

# Activate python venv (absolute path)
source "${VENV}/bin/activate"

# Move to project dir (absolute) to ensure imports/relative paths work
cd "${PROJECT_DIR}" || exit 1

# Debug info (goes to the .out file)
echo "Running job $LSB_JOBID on host $(hostname)"
echo "CWD: $(pwd)"
echo "Python: $(which python)"
echo "Dataset root: ${DATA_ROOT}"
echo "Checkpoint dir: ${SAVE_DIR}"
echo "CUDA visible devices: $CUDA_VISIBLE_DEVICES"

# Run late-fusion training (use absolute save dir)
python -u train_latefusion.py \
  --root_dir "${DATA_ROOT}" \
  --epochs 50 \
  --batch_size 8 \
  --lr 1e-2 \
  --num_workers 4 \
  --save_dir "${SAVE_DIR}" \
  --img_size 112 \
  --pretrained
