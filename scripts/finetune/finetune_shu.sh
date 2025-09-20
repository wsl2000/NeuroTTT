DATASET_ROOT="/home/ydeng/datasets"
DATASET_PROCESSED_ROOT="${DATASET_ROOT}/processed"

DATASET_PROCESSED_SHU="${DATASET_PROCESSED_ROOT}/SHU-MI/"

PRETRAINED_WEIGHTS="./CBraMod/pretrained_weights/pretrained_weights.pth"
MODEL_WEIGHTS_ROOT="./model_weights/shu/"

# python CBraMod/finetune_main.py \
#     --epochs 10 \
#     --cuda 0 \
#     --seed 8888 \
#     \
#     --batch_size 64 \
#     --lr 1e-4 \
#     --weight_decay 5e-2 \
#     --dropout 0.1 \
#     \
#     --downstream_dataset SHU-MI \
#     --datasets_dir ${DATASET_PROCESSED_SHU} \
#     --num_of_classes 2 \
#     --model_dir ${MODEL_WEIGHTS_ROOT} \
#     --use_pretrained_weights True \
#     --foundation_dir ${PRETRAINED_WEIGHTS} \
#     --pretext none


python CBraMod/finetune_main.py \
    --epochs 20 \
    --cuda 0 \
    --seed 8888 \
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
    --pretext band \
    --pretext_weight_band 0.7

    # --classifier all_patch_reps