DATASET_ROOT="/home/ydeng/datasets"
DATASET_PROCESSED_ROOT="${DATASET_ROOT}/processed"

DATASET_PROCESSED_MentalArithmetic="${DATASET_PROCESSED_ROOT}/MentalArithmetic/"

PRETRAINED_WEIGHTS="./CBraMod/pretrained_weights/pretrained_weights.pth"
MODEL_WEIGHTS_ROOT="./model_weights/MentalArithmetic/"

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
    --downstream_dataset MentalArithmetic \
    --datasets_dir ${DATASET_PROCESSED_MentalArithmetic} \
    --num_of_classes 2 \
    --model_dir ${MODEL_WEIGHTS_ROOT} \
    --use_pretrained_weights True \
    --foundation_dir ${PRETRAINED_WEIGHTS} \
    --pretext band


python CBraMod/finetune_main.py \
    --epochs 30 \
    --cuda 0 \
    --seed 8888 \
    \
    --batch_size 64 \
    --lr 1e-4 \
    --weight_decay 5e-2 \
    --dropout 0.1 \
    \
    --downstream_dataset MentalArithmetic \
    --datasets_dir ${DATASET_PROCESSED_MentalArithmetic} \
    --num_of_classes 2 \
    --model_dir ${MODEL_WEIGHTS_ROOT} \
    --use_pretrained_weights True \
    --foundation_dir ${PRETRAINED_WEIGHTS} \
    --pretext none


# python CBraMod/finetune_main.py \
#     --epochs 30 \
#     --cuda 0 \
#     --seed 8888 \
#     \
#     --batch_size 64 \
#     --lr 1e-3 \
#     --weight_decay 5e-2 \
#     --dropout 0.1 \
#     \
#     --downstream_dataset MentalArithmetic \
#     --datasets_dir ${DATASET_PROCESSED_MentalArithmetic} \
#     --num_of_classes 2 \
#     --model_dir ${MODEL_WEIGHTS_ROOT} \
#     --use_pretrained_weights True \
#     --foundation_dir ${PRETRAINED_WEIGHTS} \
#     --pretext amp
#     --pretext_weight_band 0.3 \
#     --pretext_weight_amp 0.3 \
#     --pretext_weight_phase 0.1