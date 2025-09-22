DATASET_ROOT="/work/projects/project02629/datasets"

DATASET_ORIGINAL_ROOT="${DATASET_ROOT}/dataset_dir_original/"
DATASET_PROCESSED_ROOT="${DATASET_ROOT}/processed/"

DATASET_ORIGINAL_SPEECH="${DATASET_ORIGINAL_ROOT}BCIC2020-3/"
DATASET_PROCESSED_SPEECH="${DATASET_PROCESSED_ROOT}BCIC2020-3/processed/"

PRETRAINED_WEIGHTS="/work/projects/project02629/codes/B2T-TTT/CBraMod/pretrained_weights/pretrained_weights.pth"
MODEL_WEIGHTS="/work/projects/project02629/codes/B2T-TTT/model_weights/BCIC2020-3/epoch36_acc_0.50133_kappa_0.37667_f1_0.50059.pth"

for seed in 3407 8888 0 1 2; do
    python /work/projects/project02629/codes/B2T-TTT/CBraMod/shot_main.py \
        --cuda 0 \
        --seed $seed \
        --epochs 50\
        --batch_size 64 \
        --lr 5e-5 \
        \
        --downstream_dataset BCIC2020-3 \
        --datasets_dir ${DATASET_PROCESSED_SPEECH} \
        --num_of_classes 5 \
        --model_path ${MODEL_WEIGHTS} \
        --use_pretrained_weights False \
        --foundation_dir ${PRETRAINED_WEIGHTS} \
        --classifier all_patch_reps 
done
echo "All seeds processed!"