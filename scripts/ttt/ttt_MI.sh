DATASET_ROOT="/home/ydeng/datasets/"
DATASET_PROCESSED_ROOT="${DATASET_ROOT}/processed/"

DATASET_PROCESSED_MI="${DATASET_PROCESSED_ROOT}BCICIV2a/"

PRETRAINED_WEIGHTS="./CBraMod/pretrained_weights/pretrained_weights.pth"
MODEL_WEIGHTS="/home/ydeng/code/B2T-TTT/model_weights/BCICIV2a/all/0.05_0.8/epoch6_acc_0.55122_kappa_0.40162_f1_0.53464.pth"


python CBraMod/ttt_main.py \
    --cuda 0 \
    --online True \
    --batch_size 1 \
    --ttt_lr 1e-4 \
    \
    --downstream_dataset BCIC-IV-2a \
    --datasets_dir ${DATASET_PROCESSED_MI} \
    --num_of_classes 4 \
    --model_path ${MODEL_WEIGHTS} \
    --use_pretrained_weights True \
    --foundation_dir ${PRETRAINED_WEIGHTS} \
    --classifier all_patch_reps_onelayer \
    --ttt_steps 1

# python CBraMod/ttt_main.py \
#     --cuda 0 \
#     \
#     --batch_size 1 \
#     --ttt_lr 2e-4 \
#     \
#     --downstream_dataset BCIC-IV-2a \
#     --datasets_dir ${DATASET_PROCESSED_MI} \
#     --num_of_classes 4 \
#     --model_path ${MODEL_WEIGHTS} \
#     --use_pretrained_weights True \
#     --foundation_dir ${PRETRAINED_WEIGHTS} \
#     --classifier all_patch_reps_onelayer \
#     --ttt_steps 1

# python CBraMod/ttt_main.py \
#     --cuda 0 \
#     \
#     --batch_size 1 \
#     --ttt_lr 3e-4 \
#     \
#     --downstream_dataset BCIC-IV-2a \
#     --datasets_dir ${DATASET_PROCESSED_MI} \
#     --num_of_classes 4 \
#     --model_path ${MODEL_WEIGHTS} \
#     --use_pretrained_weights True \
#     --foundation_dir ${PRETRAINED_WEIGHTS} \
#     --classifier all_patch_reps_onelayer \
#     --ttt_steps 1

# python CBraMod/ttt_main.py \
#     --cuda 0 \
#     \
#     --batch_size 1 \
#     --ttt_lr 5e-4 \
#     \
#     --downstream_dataset BCIC-IV-2a \
#     --datasets_dir ${DATASET_PROCESSED_MI} \
#     --num_of_classes 4 \
#     --model_path ${MODEL_WEIGHTS} \
#     --use_pretrained_weights True \
#     --foundation_dir ${PRETRAINED_WEIGHTS} \
#     --classifier all_patch_reps_onelayer \
#     --ttt_steps 1


# python CBraMod/ttt_main.py \
#     --cuda 0 \
#      \
#     --batch_size 1 \
#     --ttt_lr 7e-4 \
#     \
#     --downstream_dataset BCIC-IV-2a \
#     --datasets_dir ${DATASET_PROCESSED_MI} \
#     --num_of_classes 4 \
#     --model_path ${MODEL_WEIGHTS} \
#     --use_pretrained_weights True \
#     --foundation_dir ${PRETRAINED_WEIGHTS} \
#     --classifier all_patch_reps_onelayer \
#     --ttt_steps 1
