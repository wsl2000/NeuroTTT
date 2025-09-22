DATASET_ROOT="/home/ydeng/datasets"
DATASET_PROCESSED_ROOT="${DATASET_ROOT}/processed"

DATASET_PROCESSED_MentalArithmetic="${DATASET_PROCESSED_ROOT}/MentalArithmetic/"

PRETRAINED_WEIGHTS="./CBraMod/pretrained_weights/pretrained_weights.pth"
MODEL_WEIGHTS="/home/ydeng/code/B2T-TTT/model_weights/MentalArithmetic/all/0.1_0.2/epoch11_acc_0.76736_pr_0.58201_roc_0.82248.pth"

python CBraMod/ttt_main.py \
    --cuda 0 \
 \
    --batch_size 1 \
    --ttt_lr 1e-6 \
    \
    --downstream_dataset MentalArithmetic \
    --datasets_dir ${DATASET_PROCESSED_MentalArithmetic} \
    --num_of_classes 5 \
    --model_path ${MODEL_WEIGHTS} \
    --use_pretrained_weights True \
    --foundation_dir ${PRETRAINED_WEIGHTS} \
    --classifier all_patch_reps \
    --online 1 \
    --ttt_steps 1

python CBraMod/ttt_main.py \
    --cuda 0 \
 \
    --batch_size 1 \
    --ttt_lr 2e-6 \
    \
    --downstream_dataset MentalArithmetic \
    --datasets_dir ${DATASET_PROCESSED_MentalArithmetic} \
    --num_of_classes 5 \
    --model_path ${MODEL_WEIGHTS} \
    --use_pretrained_weights True \
    --foundation_dir ${PRETRAINED_WEIGHTS} \
    --classifier all_patch_reps \
    --online 1 \
    --ttt_steps 1

python CBraMod/ttt_main.py \
    --cuda 0 \
 \
    --batch_size 1 \
    --ttt_lr 3e-6 \
    \
    --downstream_dataset MentalArithmetic \
    --datasets_dir ${DATASET_PROCESSED_MentalArithmetic} \
    --num_of_classes 5 \
    --model_path ${MODEL_WEIGHTS} \
    --use_pretrained_weights True \
    --foundation_dir ${PRETRAINED_WEIGHTS} \
    --classifier all_patch_reps \
    --online 1 \
    --ttt_steps 1

python CBraMod/ttt_main.py \
    --cuda 0 \
 \
    --batch_size 1 \
    --ttt_lr 5e-6 \
    \
    --downstream_dataset MentalArithmetic \
    --datasets_dir ${DATASET_PROCESSED_MentalArithmetic} \
    --num_of_classes 5 \
    --model_path ${MODEL_WEIGHTS} \
    --use_pretrained_weights True \
    --foundation_dir ${PRETRAINED_WEIGHTS} \
    --classifier all_patch_reps \
    --online 1 \
    --ttt_steps 1


python CBraMod/ttt_main.py \
    --cuda 0 \
 \
    --batch_size 1 \
    --ttt_lr 7e-6 \
    \
    --downstream_dataset MentalArithmetic \
    --datasets_dir ${DATASET_PROCESSED_MentalArithmetic} \
    --num_of_classes 5 \
    --model_path ${MODEL_WEIGHTS} \
    --use_pretrained_weights True \
    --foundation_dir ${PRETRAINED_WEIGHTS} \
    --classifier all_patch_reps \
    --online 1 \
    --ttt_steps 1
