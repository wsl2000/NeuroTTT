# preprocess the data

DATASET_ROOT="/home/ydeng/datasets"
DATASET_ORIGINAL_ROOT="${DATASET_ROOT}/dataset_dir_original"
DATASET_PROCESSED_ROOT="${DATASET_ROOT}/processed"

DATASET_ORIGINAL_SHU="${DATASET_ORIGINAL_ROOT}/SHU-MI/mat/"
DATASET_PROCESSED_SHU="${DATASET_PROCESSED_ROOT}/SHU-MI/"

python CBraMod/preprocessing/preprocessing_shu.py \
    --original_dir ${DATASET_ORIGINAL_SHU} \
    --processed_dir ${DATASET_PROCESSED_SHU}
