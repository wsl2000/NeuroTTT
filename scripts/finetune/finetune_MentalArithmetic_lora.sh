DATASET_ROOT="/work/projects/project02629/datasets/"
DATASET_PROCESSED_ROOT="${DATASET_ROOT}/processed"

DATASET_PROCESSED_MentalArithmetic="${DATASET_PROCESSED_ROOT}/MentalArithmetic/"

PRETRAINED_WEIGHTS="./CBraMod/pretrained_weights/pretrained_weights.pth"
MODEL_WEIGHTS_ROOT="./model_weights/MentalArithmetic/"

RESULTS_DIR="./results/CBraMod/MentalArithmetic/lora/"

for seed in 3407 8888 0 1 2 
do
    echo "Processing seed: $seed"
    python CBraMod/finetune_main.py \
        --epochs 20 \
        --cuda 0 \
        --seed $seed \
        --batch_size 32 \
        --lr 1e-4 \
        --multi_lr 0 \
        --weight_decay 5e-2 \
        --dropout 0.1 \
        --use_lora True \
        --lora_r 64 \
        --lora_alpha 64 \
        --lora_dropout 0.01 \
        --return_test_results True \
        --downstream_dataset MentalArithmetic \
        --datasets_dir ${DATASET_PROCESSED_MentalArithmetic} \
        --num_of_classes 2 \
        --model_dir ${MODEL_WEIGHTS_ROOT} \
        --use_pretrained_weights True \
        --foundation_dir ${PRETRAINED_WEIGHTS} \
        --classifier all_patch_reps \
        --pretext None \
        --results_dir ${RESULTS_DIR}
done
echo "All subjects processed!"

