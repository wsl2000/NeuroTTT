# preprocess the data

DATASET_ROOT="/home/ydeng/datasets"
DATASET_ORIGINAL_ROOT="${DATASET_ROOT}/dataset_dir_original"
DATASET_PROCESSED_ROOT="${DATASET_ROOT}/processed"

DATASET_ORIGINAL_SHU="${DATASET_ORIGINAL_ROOT}/ISRUC"
DATASET_PROCESSED_SHU="${DATASET_PROCESSED_ROOT}/ISRUC/"

python CBraMod/preprocessing/ISRUC/prepare_ISRUC_1.py \
    --original_dir ${DATASET_ORIGINAL_SHU} \
    --processed_dir ${DATASET_PROCESSED_SHU}