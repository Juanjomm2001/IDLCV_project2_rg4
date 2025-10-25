#!/bin/bash
#BSUB -q c02516
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -J ucf_train_perframe
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=20GB]"
#BSUB -W 08:00

# IMPORTANT: use ABSOLUTE paths in BSUB -o/-e
# Replace the /zhome/... path below with your actual home if different
#BSUB -o /zhome/e5/4/223819/IDLCV_project2/logs/train.%J.out
#BSUB -e /zhome/e5/4/223819/IDLCV_project2/logs/train.%J.err

PROJECT_DIR=/zhome/e5/4/223819/IDLCV_project2
DATA_ROOT=${PROJECT_DIR}/ufc10   # <-- absolute dataset path

# Create folders locally BEFORE job submission (also safe to keep here)
mkdir -p "${PROJECT_DIR}/logs" "${PROJECT_DIR}/checkpoints"

# Activate python venv (absolute path)
source "${PROJECT_DIR}/venv/bin/activate"

cd "${PROJECT_DIR}" || exit 1

echo "Running job $LSB_JOBID on host $(hostname)"
echo "CWD: $(pwd)"
echo "Python: $(which python)"
echo "Dataset root: ${DATA_ROOT}"
echo "CUDA visible devices: $CUDA_VISIBLE_DEVICES"

python per_frame.py \
  --root_dir "${DATA_ROOT}" \
  --epochs 50 \
  --batch_size 64 \
  --lr 1e-2 \
  --num_workers 4 \
  --save_dir ./checkpoints
