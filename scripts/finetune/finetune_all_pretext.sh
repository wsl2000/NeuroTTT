DATASET_ROOT="/home/ydeng/datasets/"
DATASET_PROCESSED_ROOT="${DATASET_ROOT}/processed/"

DATASET_PROCESSED_SPEECH="${DATASET_PROCESSED_ROOT}BCICIV2a/"

PRETRAINED_WEIGHTS="./CBraMod/pretrained_weights/pretrained_weights.pth"
MODEL_WEIGHTS_ROOT="./model_weights/BCICIV2a/"

SPLIT_CONFIG="./configs/speech_dataset_default.yaml"

python CBraMod/finetune_main.py \
    --epochs 20 \
    --cuda 0 \
    --seed 888 \
    --batch_size 64 \
    --lr 5e-4 \
    --split_config ${SPLIT_CONFIG} \
    --multi_lr 0 \
    --weight_decay 5e-2 \
    --dropout 0.1 \
    \
    --downstream_dataset BCIC-IV-2a \
    --datasets_dir ${DATASET_PROCESSED_SPEECH} \
    --num_of_classes 4 \
    --model_dir ${MODEL_WEIGHTS_ROOT} \
    --use_pretrained_weights True \
    --foundation_dir ${PRETRAINED_WEIGHTS} \
    --classifier all_patch_reps_onelayer \
    --pretext all \
    --pretext_weight_band 0.05 \
    --pretext_weight_temporal 0.8


python CBraMod/finetune_main.py \
    --epochs 20 \
    --cuda 0 \
    --seed 8888 \
    --batch_size 64 \
    --lr 5e-4 \
    --split_config ${SPLIT_CONFIG} \
    --multi_lr 0 \
    --weight_decay 5e-2 \
    --dropout 0.1 \
    \
    --downstream_dataset BCIC-IV-2a \
    --datasets_dir ${DATASET_PROCESSED_SPEECH} \
    --num_of_classes 4 \
    --model_dir ${MODEL_WEIGHTS_ROOT} \
    --use_pretrained_weights True \
    --foundation_dir ${PRETRAINED_WEIGHTS} \
    --classifier all_patch_reps_onelayer \
    --pretext all \
    --pretext_weight_band 0.05 \
    --pretext_weight_temporal 0.8

python CBraMod/finetune_main.py \
    --epochs 20 \
    --cuda 0 \
    --seed 123 \
    --batch_size 64 \
    --lr 5e-4 \
    --split_config ${SPLIT_CONFIG} \
    --multi_lr 0 \
    --weight_decay 5e-2 \
    --dropout 0.1 \
    \
    --downstream_dataset BCIC-IV-2a \
    --datasets_dir ${DATASET_PROCESSED_SPEECH} \
    --num_of_classes 4 \
    --model_dir ${MODEL_WEIGHTS_ROOT} \
    --use_pretrained_weights True \
    --foundation_dir ${PRETRAINED_WEIGHTS} \
    --classifier all_patch_reps_onelayer \
    --pretext all \
    --pretext_weight_band 0.05 \
    --pretext_weight_temporal 0.8


python CBraMod/finetune_main.py \
    --epochs 20 \
    --cuda 0 \
    --seed 2 \
    --batch_size 64 \
    --lr 5e-4 \
    --split_config ${SPLIT_CONFIG} \
    --multi_lr 0 \
    --weight_decay 5e-2 \
    --dropout 0.1 \
    \
    --downstream_dataset BCIC-IV-2a \
    --datasets_dir ${DATASET_PROCESSED_SPEECH} \
    --num_of_classes 4 \
    --model_dir ${MODEL_WEIGHTS_ROOT} \
    --use_pretrained_weights True \
    --foundation_dir ${PRETRAINED_WEIGHTS} \
    --classifier all_patch_reps_onelayer \
    --pretext all \
    --pretext_weight_band 0.05 \
    --pretext_weight_temporal 0.8

python CBraMod/finetune_main.py \
    --epochs 20 \
    --cuda 0 \
    --seed 0 \
    --batch_size 64 \
    --lr 5e-4 \
    --split_config ${SPLIT_CONFIG} \
    --multi_lr 0 \
    --weight_decay 5e-2 \
    --dropout 0.1 \
    \
    --downstream_dataset BCIC-IV-2a \
    --datasets_dir ${DATASET_PROCESSED_SPEECH} \
    --num_of_classes 4 \
    --model_dir ${MODEL_WEIGHTS_ROOT} \
    --use_pretrained_weights True \
    --foundation_dir ${PRETRAINED_WEIGHTS} \
    --classifier all_patch_reps_onelayer \
    --pretext all \
    --pretext_weight_band 0.05 \
    --pretext_weight_temporal 0.8