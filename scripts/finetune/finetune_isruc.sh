DATASET_ROOT="/home/ydeng/datasets"
DATASET_PROCESSED_ROOT="${DATASET_ROOT}/processed"

DATASET_PROCESSED_ISRUC="${DATASET_PROCESSED_ROOT}/ISRUC/"

PRETRAINED_WEIGHTS="./CBraMod/pretrained_weights/pretrained_weights.pth"
MODEL_WEIGHTS_ROOT="./model_weights/isruc/"

python CBraMod/finetune_main.py \
    --epochs 40 \
    --cuda 0 \
    --seed 8888 \
    \
    --batch_size 16 \
    --lr 1e-4 \
    --weight_decay 5e-2 \
    --dropout 0.1 \
    \
    --downstream_dataset ISRUC \
    --datasets_dir ${DATASET_PROCESSED_ISRUC} \
    --num_of_classes 5 \
    --model_dir ${MODEL_WEIGHTS_ROOT} \
    --use_pretrained_weights True \
    --foundation_dir ${PRETRAINED_WEIGHTS} \
    --pretext band \
    --pretext_weight_band 0.8 \

    # --classifier all_patch_reps