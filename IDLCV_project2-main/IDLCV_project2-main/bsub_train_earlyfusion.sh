#!/bin/bash
#BSUB -q c02516
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -J ucf_earlyfusion
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=20GB]"
#BSUB -W 08:00

#BSUB -o /zhome/e5/4/223819/IDLCV_project2/logs/earlyfusion.%J.out
#BSUB -e /zhome/e5/4/223819/IDLCV_project2/logs/earlyfusion.%J.err

PROJECT_DIR=/zhome/e5/4/223819/IDLCV_project2
DATA_ROOT=${PROJECT_DIR}/ufc10   # <-- absolute dataset path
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

python -u train_earlyfusion.py \
  --root_dir "${DATA_ROOT}" \
  --epochs 50 \
  --batch_size 8 \
  --lr 1e-3 \
  --num_workers 4 \
  --save_dir "${SAVE_DIR}" \
  --img_size 112 \
  --num_frames 10 \
  --pretrained
