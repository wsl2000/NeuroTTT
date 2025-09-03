DATASET_ROOT="/home/ydeng/datasets/"
DATASET_ORIGINAL_ROOT="${DATASET_ROOT}/dataset_dir_original/"
DATASET_PROCESSED_ROOT="${DATASET_ROOT}processed/"

DATASET_ORIGINAL_SPEECH="${DATASET_ORIGINAL_ROOT}BCIC2020-3/"
DATASET_PROCESSED_SPEECH="${DATASET_PROCESSED_ROOT}BCIC2020-3/"

PRETRAINED_WEIGHTS="./CBraMod/pretrained_weights/pretrained_weights.pth"
MODEL_WEIGHTS="./model_weights/BCIC2020-3/epoch185_acc_0.51067_kappa_0.38833_f1_0.51084.pth"

python CBraMod/ttt_main.py \
    --cuda 0 \
    \
    --batch_size 1 \
    --ttt_lr 1e-3 \
    \
    --downstream_dataset BCIC2020-3 \
    --datasets_dir ${DATASET_PROCESSED_SPEECH} \
    --num_of_classes 5 \
    --model_path ${MODEL_WEIGHTS} \
    --use_pretrained_weights True \
    --foundation_dir ${PRETRAINED_WEIGHTS} \
    --classifier all_patch_reps \
    --ttt_steps 1