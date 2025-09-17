DATASET_ROOT="/home/ydeng/datasets/"
DATASET_ORIGINAL_ROOT="${DATASET_ROOT}/dataset_dir_original/"
DATASET_PROCESSED_ROOT="${DATASET_ROOT}processed/"

DATASET_ORIGINAL_SPEECH="${DATASET_ORIGINAL_ROOT}BCIC2020-3/"
DATASET_PROCESSED_SPEECH="${DATASET_PROCESSED_ROOT}BCIC2020-3/"

PRETRAINED_WEIGHTS="./CBraMod/pretrained_weights/pretrained_weights.pth"
MODEL_WEIGHTS_ROOT="./model_weights/BCIC2020-3/"
Jigsaw_WEIGHTS_ROOT="./model_weights/BCIC2020-3/jigsaw/"
Reverse_WEIGHTS_ROOT="./model_weights/BCIC2020-3/reverse/"
Phase_WEIGHTS_ROOT="./model_weights/BCIC2020-3/phase/"

python CBraMod/finetune_main.py \
    --epochs 300 \
    --cuda 0 \
    --seed 8888 \
    --batch_size 64 \
    --lr 5e-4 \
    --multi_lr 0 \
    --weight_decay 5e-2 \
    --dropout 0.1 \
    \
    --downstream_dataset BCIC2020-3 \
    --datasets_dir ${DATASET_PROCESSED_SPEECH} \
    --num_of_classes 5 \
    --model_dir ${MODEL_WEIGHTS_ROOT} \
    --use_pretrained_weights True \
    --foundation_dir ${PRETRAINED_WEIGHTS} \
    --classifier all_patch_reps \
    --pretext none \

    
python CBraMod/finetune_main.py \
    --epochs 250 \
    --cuda 0 \
    --seed 8888 \
    --batch_size 64 \
    --lr 5e-4 \
    --multi_lr 0 \
    --weight_decay 5e-2 \
    --dropout 0.1 \
    \
    --downstream_dataset BCIC2020-3 \
    --datasets_dir ${DATASET_PROCESSED_SPEECH} \
    --num_of_classes 5 \
    --model_dir ${Jigsaw_WEIGHTS_ROOT} \
    --use_pretrained_weights True \
    --foundation_dir ${PRETRAINED_WEIGHTS} \
    --classifier all_patch_reps \
    --pretext jigsaw \
    --pretext_weight_jigsaw 0.8 \
