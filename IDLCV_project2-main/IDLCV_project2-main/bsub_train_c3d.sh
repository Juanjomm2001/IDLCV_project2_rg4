#!/bin/bash
#BSUB -q c02516
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -J ucf_c3d
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=20GB]"
#BSUB -W 08:00

#BSUB -o /zhome/e5/4/223819/IDLCV_project2/logs/c3d.%J.out
#BSUB -e /zhome/e5/4/223819/IDLCV_project2/logs/c3d.%J.err

PROJECT_DIR=/zhome/e5/4/223819/IDLCV_project2
DATA_ROOT=/dtu/datasets1/02516/ucf101_noleakage
SAVE_DIR=${PROJECT_DIR}/checkpoints
VENV=${PROJECT_DIR}/venv

mkdir -p "${PROJECT_DIR}/logs" "${PROJECT_DIR}/checkpoints"

source "${VENV}/bin/activate"

cd "${PROJECT_DIR}" || exit 1

echo "Running job $LSB_JOBID on host $(hostname)"
echo "CWD: $(pwd)"
echo "Python: $(which python)"
echo "Dataset root: ${DATA_ROOT}"
echo "CUDA visible devices: $CUDA_VISIBLE_DEVICES"

python -u train_c3d.py \
  --root_dir "${DATA_ROOT}" \
  --epochs 50 \
  --batch_size 4 \
  --lr 1e-4 \
  --num_workers 4 \
  --save_dir "${SAVE_DIR}" \
  --img_size 112 \
  --pretrained
