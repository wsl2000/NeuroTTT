# preprocess the data

DATASET_ROOT="/home/ydeng/datasets"
DATASET_ORIGINAL_ROOT="${DATASET_ROOT}/dataset_dir_original"
DATASET_PROCESSED_ROOT="${DATASET_ROOT}/processed"

DATASET_ORIGINAL_SEED="${DATASET_ORIGINAL_ROOT}/SEED-V/EEG_raw"
DATASET_PROCESSED_SEED="${DATASET_PROCESSED_ROOT}/SEED-V/"

python CBraMod/preprocessing/preprocessing_SEEDV.py \
    --original_dir ${DATASET_ORIGINAL_SEED} \
    --processed_dir ${DATASET_PROCESSED_SEED}
