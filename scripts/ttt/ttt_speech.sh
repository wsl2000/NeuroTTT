DATASET_ROOT="/home/ydeng/datasets/"
DATASET_ORIGINAL_ROOT="${DATASET_ROOT}/dataset_dir_original/"
DATASET_PROCESSED_ROOT="${DATASET_ROOT}processed/"

DATASET_ORIGINAL_SPEECH="${DATASET_ORIGINAL_ROOT}BCIC2020-3/"
DATASET_PROCESSED_SPEECH="${DATASET_PROCESSED_ROOT}BCIC2020-3/"

PRETRAINED_WEIGHTS="./CBraMod/pretrained_weights/pretrained_weights.pth"
MODEL_WEIGHTS="./model_weights/BCIC2020-3/all/0.4_epoch153_acc_0.57333_kappa_0.46667_f1_0.57367.pth"
SPLIT_CONFIG="./configs/speech_dataset_default.yaml"


python CBraMod/ttt_main.py \
    --cuda 0 \
    \
    --batch_size 1 \
    --ttt_lr 1e-4 \
    --split_config ${SPLIT_CONFIG} \
    \
    --downstream_dataset BCIC2020-3 \
    --datasets_dir ${DATASET_PROCESSED_SPEECH} \
    --num_of_classes 5 \
    --model_path ${MODEL_WEIGHTS} \
    --use_pretrained_weights True \
    --foundation_dir ${PRETRAINED_WEIGHTS} \
    --classifier all_patch_reps \
    --ttt_steps 1

python CBraMod/ttt_main.py \
    --cuda 0 \
    \
    --batch_size 1 \
    --ttt_lr 2e-4 \
    --split_config ${SPLIT_CONFIG} \
    \
    --downstream_dataset BCIC2020-3 \
    --datasets_dir ${DATASET_PROCESSED_SPEECH} \
    --num_of_classes 5 \
    --model_path ${MODEL_WEIGHTS} \
    --use_pretrained_weights True \
    --foundation_dir ${PRETRAINED_WEIGHTS} \
    --classifier all_patch_reps \
    --ttt_steps 1

python CBraMod/ttt_main.py \
    --cuda 0 \
    \
    --batch_size 1 \
    --ttt_lr 3e-4 \
    --split_config ${SPLIT_CONFIG} \
    \
    --downstream_dataset BCIC2020-3 \
    --datasets_dir ${DATASET_PROCESSED_SPEECH} \
    --num_of_classes 5 \
    --model_path ${MODEL_WEIGHTS} \
    --use_pretrained_weights True \
    --foundation_dir ${PRETRAINED_WEIGHTS} \
    --classifier all_patch_reps \
    --ttt_steps 1

python CBraMod/ttt_main.py \
    --cuda 0 \
    \
    --batch_size 1 \
    --ttt_lr 5e-4 \
    --split_config ${SPLIT_CONFIG} \
    \
    --downstream_dataset BCIC2020-3 \
    --datasets_dir ${DATASET_PROCESSED_SPEECH} \
    --num_of_classes 5 \
    --model_path ${MODEL_WEIGHTS} \
    --use_pretrained_weights True \
    --foundation_dir ${PRETRAINED_WEIGHTS} \
    --classifier all_patch_reps \
    --ttt_steps 1


python CBraMod/ttt_main.py \
    --cuda 0 \
    \
    --batch_size 1 \
    --ttt_lr 7e-4 \
    --split_config ${SPLIT_CONFIG} \
    \
    --downstream_dataset BCIC2020-3 \
    --datasets_dir ${DATASET_PROCESSED_SPEECH} \
    --num_of_classes 5 \
    --model_path ${MODEL_WEIGHTS} \
    --use_pretrained_weights True \
    --foundation_dir ${PRETRAINED_WEIGHTS} \
    --classifier all_patch_reps \
    --ttt_steps 1
