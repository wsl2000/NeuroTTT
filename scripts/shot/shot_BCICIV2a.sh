DATASET_ROOT="/work/projects/project02629/datasets"

DATASET_ORIGINAL_ROOT="${DATASET_ROOT}/dataset_dir_original/"
DATASET_PROCESSED_ROOT="${DATASET_ROOT}/processed/"

DATASET_ORIGINAL_SPEECH="${DATASET_ORIGINAL_ROOT}BCICIV2a/"
DATASET_PROCESSED_SPEECH="${DATASET_PROCESSED_ROOT}BCICIV2a/"

PRETRAINED_WEIGHTS="/work/projects/project02629/codes/B2T-TTT/CBraMod/pretrained_weights/pretrained_weights.pth"

MODEL_WEIGHTS="/work/projects/project02629/codes/B2T-TTT/model_weights/BCICIV2a/epoch5_acc_0.50521_kappa_0.34028_f1_0.48112.pth"

RESULTS_DIR="./results/CBraMod/BCICIV2a/shot/"

for seed in 3407 8888 0 1 2; do
    python /work/projects/project02629/codes/B2T-TTT/CBraMod/shot_main.py \
        --cuda 0 \
        --seed $seed \
        --epochs 20\
        --batch_size 64 \
        --lr 5e-5 \
        --weight_decay 1e-4 \
        --dropout 0.5 \
        --results_dir ${RESULTS_DIR} \
        \
        --downstream_dataset BCICIV2a\
        --datasets_dir ${DATASET_PROCESSED_SPEECH} \
        --num_of_classes 4 \
        --model_path ${MODEL_WEIGHTS} \
        --use_pretrained_weights False \
        --foundation_dir ${PRETRAINED_WEIGHTS} \
        --classifier all_patch_reps_onelayer
done
echo "All seeds processed!"