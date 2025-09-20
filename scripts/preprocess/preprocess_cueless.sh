DATASET_ROOT="/work/projects/project02629/datasets/"
DATASET_ORIGINAL_ROOT="${DATASET_ROOT}/dataset_dir_original/"
DATASET_PROCESSED_ROOT="${DATASET_ROOT}/processed/"

DATASET_PROCESSED_CUELESS_TOP="${DATASET_PROCESSED_ROOT}/cueless/"
DATASET_PROCESSED_CUELESS="${DATASET_PROCESSED_CUELESS_TOP}/cueless_EEG_subject_identification/Dataset/derivatives/preprocessed_eeg"

python CBraMod/preprocessing/preprocessing_cueless.py \
    --processed_dir ${DATASET_PROCESSED_CUELESS}