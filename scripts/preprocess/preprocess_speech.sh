# preprocess the data

DATASET_ROOT="/work/projects/project02629/datasets/"
DATASET_ORIGINAL_ROOT="${DATASET_ROOT}/dataset_dir_original/"
DATASET_PROCESSED_ROOT="${DATASET_ROOT}/processed/"

DATASET_ORIGINAL_SPEECH="${DATASET_ORIGINAL_ROOT}/BCIC2020-3/"
DATASET_PROCESSED_SPEECH="${DATASET_PROCESSED_ROOT}/BCIC2020-3/"

python CBraMod/preprocessing/preprocessing_speech.py \
    --original_dir ${DATASET_ORIGINAL_SPEECH} \
    --processed_dir ${DATASET_PROCESSED_SPEECH}
