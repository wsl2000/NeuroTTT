DATASET_ROOT="/work/projects/project02629/datasets/"
DATASET_ORIGINAL_ROOT="${DATASET_ROOT}/dataset_dir_original/"
DATASET_PROCESSED_ROOT="${DATASET_ROOT}/processed/"

DATASET_PROCESSED_CUELESS_TOP="${DATASET_PROCESSED_ROOT}/cueless/"
DATASET_PROCESSED_CUELESS="${DATASET_PROCESSED_CUELESS_TOP}/cueless_EEG_subject_identification/Dataset/derivatives/preprocessed_eeg"

rm -rf ${DATASET_PROCESSED_CUELESS_TOP}
mkdir -p ${DATASET_PROCESSED_CUELESS_TOP}
cd ${DATASET_PROCESSED_CUELESS_TOP}

eval `ssh-agent -s`
ssh-add ~/.ssh/id_rsa_yangshen
git lfs install 
git lfs clone git@hf.co:datasets/Alidr79/cueless_EEG_subject_identification

# Note: this might stuck in 100% download, just stop it



