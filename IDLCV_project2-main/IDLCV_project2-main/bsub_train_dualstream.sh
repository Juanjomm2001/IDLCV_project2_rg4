#!/bin/bash
#BSUB -q c02516
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -J dualstream_ucf
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=24GB]"
#BSUB -W 08:00

#BSUB -o /zhome/e5/4/223819/IDLCV_project2/logs/dualstream.%J.out
#BSUB -e /zhome/e5/4/223819/IDLCV_project2/logs/dualstream.%J.err

PROJECT_DIR=/zhome/e5/4/223819/IDLCV_project2
DATA_ROOT=/dtu/datasets1/02516/ucf101_noleakage
SAVE_DIR=${PROJECT_DIR}/checkpoints
VENV=${PROJECT_DIR}/venv

mkdir -p "${PROJECT_DIR}/logs" "${PROJECT_DIR}/checkpoints"

source "${VENV}/bin/activate"
cd "${PROJECT_DIR}" || exit 1

echo "Running job $LSB_JOBID on $(hostname)"
echo "Dataset root: ${DATA_ROOT}"
echo "CUDA visible devices: $CUDA_VISIBLE_DEVICES"

python -u train_dualstream.py \
  --root_dir "${DATA_ROOT}" \
  --epochs 50 \
  --batch_size 4 \
  --lr 1e-4 \
  --num_workers 4 \
  --img_size 112 \
  --num_frames 10 \
  --save_dir "${SAVE_DIR}" \
  --pretrained
