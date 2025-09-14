DATASET_ROOT="/work/projects/project02629/datasets/"
DATASET_ORIGINAL_ROOT="${DATASET_ROOT}/dataset_dir_original/"
DATASET_PROCESSED_ROOT="${DATASET_ROOT}/processed/"

DATASET_PROCESSED_CUELESS="${DATASET_PROCESSED_ROOT}/cueless/"

git lfs install
rm -rf ${DATASET_PROCESSED_CUELESS}/tmp/
mkdir -p ${DATASET_PROCESSED_CUELESS}/tmp/
cd ${DATASET_PROCESSED_CUELESS}/tmp/
git clone git@hf.co:datasets/Alidr79/cueless_EEG_subject_identification
cd ../
mv ./tmp/cueless_EEG_subject_identification/Dataset/derivatives/preprocessed_eeg/* .
rm -rf ./tmp/