# preprocess the data

DATASET_ROOT="/work/projects/project02629/datasets/"
DATASET_ORIGINAL_ROOT="${DATASET_ROOT}/dataset_dir_original/"
DATASET_PROCESSED_ROOT="${DATASET_ROOT}/processed/"

DATASET_ORIGINAL_SHU="${DATASET_ORIGINAL_ROOT}/SHU/mat_files/mat/"
DATASET_PROCESSED_SHU="${DATASET_PROCESSED_ROOT}/SHU/"

python CBraMod/preprocessing/preprocessing_shu.py \
    --original_dir ${DATASET_ORIGINAL_SHU} \
    --processed_dir ${DATASET_PROCESSED_SHU}
