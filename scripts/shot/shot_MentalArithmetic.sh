DATASET_ROOT="/work/projects/project02629/datasets"

DATASET_ORIGINAL_ROOT="${DATASET_ROOT}/dataset_dir_original/"
DATASET_PROCESSED_ROOT="${DATASET_ROOT}/processed/"

DATASET_ORIGINAL_STRESS="${DATASET_ORIGINAL_ROOT}MentalArithmetic/"
DATASET_PROCESSED_STRESS="${DATASET_PROCESSED_ROOT}MentalArithmetic/"

PRETRAINED_WEIGHTS="/work/projects/project02629/codes/B2T-TTT/CBraMod/pretrained_weights/pretrained_weights.pth"

#MODEL_WEIGHTS="/work/projects/project02629/codes/B2T-TTT/model_weights/MentalArithmetic/epoch6_acc_0.61111_pr_0.47295_roc_0.76823.pth"
MODEL_WEIGHTS="/work/projects/project02629/codes/B2T-TTT/model_weights/MentalArithmetic/epoch10_acc_0.69097_pr_0.53116_roc_0.76100.pth"


RESULTS_DIR="./results/CBraMod/MentalArithmetic/shot/"

for seed in 3407 8888 0 1 2; do
    python /work/projects/project02629/codes/B2T-TTT/CBraMod/shot_main.py \
        --cuda 0 \
        --seed $seed \
        --epochs 20\
        --batch_size 64 \
        --lr 5e-4 \
        --weight_decay 1e-4 \
        --dropout 0.5 \
        --results_dir ${RESULTS_DIR} \
        \
        --downstream_dataset MentalArithmetic \
        --datasets_dir ${DATASET_PROCESSED_STRESS} \
        --num_of_classes 2 \
        --model_path ${MODEL_WEIGHTS} \
        --use_pretrained_weights False \
        --foundation_dir ${PRETRAINED_WEIGHTS} \
        --classifier all_patch_reps 
done
echo "All seeds processed!"