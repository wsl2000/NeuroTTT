# preprocess the data

DATASET_ROOT="/home/ydeng/datasets/"
DATASET_ORIGINAL_ROOT="${DATASET_ROOT}/dataset_dir_original/"
DATASET_PROCESSED_ROOT="${DATASET_ROOT}/processed/"

DATASET_ORIGINAL_GWILLIAMS="${DATASET_ORIGINAL_ROOT}/Gwilliams/"
DATASET_PROCESSED_GWILLIAMS="${DATASET_PROCESSED_ROOT}/Gwilliams/"

echo "Removing ${DATASET_PROCESSED_GWILLIAMS}"
rm -r ${DATASET_PROCESSED_GWILLIAMS}

python the-brains-bitter-lesson/data/preprocess.py \
    --dataset gwilliams2022 \
    --config the-brains-bitter-lesson/datasets.yaml \
    --original_root ${DATASET_ORIGINAL_GWILLIAMS} \
    --processed_root ${DATASET_PROCESSED_GWILLIAMS}
