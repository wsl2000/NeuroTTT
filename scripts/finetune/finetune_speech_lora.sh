DATASET_ROOT="/work/projects/project02629/datasets/"
DATASET_ORIGINAL_ROOT="${DATASET_ROOT}dataset_dir_original/"
DATASET_PROCESSED_ROOT="${DATASET_ROOT}processed/"

DATASET_ORIGINAL_SPEECH="${DATASET_ORIGINAL_ROOT}BCIC2020-3/"
DATASET_PROCESSED_SPEECH="${DATASET_PROCESSED_ROOT}BCIC2020-3/processed/"

PRETRAINED_WEIGHTS="/work/projects/project02629/codes/B2T-TTT/CBraMod/pretrained_weights/pretrained_weights.pth"
MODEL_WEIGHTS_ROOT="./model_weights/BCIC2020-3/"

SPLIT_CONFIG="/work/projects/project02629/codes/B2T-TTT/configs/speech_dataset_default.yaml"
RESULTS_DIR="./results/CBraMod/speech/lora/"

for seed in 3407 8888 0 1 2 
do
    echo "Processing seed: $seed"
    python CBraMod/finetune_main.py \
        --epochs 50 \
        --cuda 0 \
        --seed $seed \
        --batch_size 32 \
        --lr 5e-4 \
        --split_config ${SPLIT_CONFIG} \
        --multi_lr 0 \
        --weight_decay 5e-2 \
        --dropout 0.1 \
        --use_lora True \
        --lora_r 64 \
        --lora_alpha 64 \
        --lora_dropout 0.01 \
        --return_test_results True \
        --downstream_dataset BCIC2020-3 \
        --datasets_dir ${DATASET_PROCESSED_SPEECH} \
        --num_of_classes 5 \
        --model_dir ${MODEL_WEIGHTS_ROOT} \
        --use_pretrained_weights True \
        --foundation_dir ${PRETRAINED_WEIGHTS} \
        --classifier all_patch_reps \
        --pretext None \
        --results_dir ${RESULTS_DIR}
done
echo "All subjects processed!"
