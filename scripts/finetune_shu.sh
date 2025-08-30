DATASET_ROOT="/work/projects/project02629/datasets/"
DATASET_ORIGINAL_ROOT="${DATASET_ROOT}/dataset_dir_original/"
DATASET_PROCESSED_ROOT="${DATASET_ROOT}/processed/"

DATASET_ORIGINAL_SHU="${DATASET_ORIGINAL_ROOT}/SHU/mat_files/mat/"
DATASET_PROCESSED_SHU="${DATASET_PROCESSED_ROOT}/SHU/"

PRETRAINED_WEIGHTS="./CBraMod/pretrained_weights/pretrained_weights.pth"
MODEL_WEIGHTS_ROOT="./model_weights/shu/"

python CBraMod/finetune_main.py \
    --epochs 50 \
    --cuda 0 \
    \
    --batch_size 64 \
    --lr 1e-4 \
    --weight_decay 5e-2 \
    --dropout 0.1 \
    \
    --downstream_dataset SHU-MI \
    --datasets_dir ${DATASET_PROCESSED_SHU} \
    --num_of_classes 2 \
    --model_dir ${MODEL_WEIGHTS_ROOT} \
    --use_pretrained_weights True \
    --foundation_dir ${PRETRAINED_WEIGHTS} \