DATASET_ROOT="/work/projects/project02629/datasets/"
DATASET_ORIGINAL_ROOT="${DATASET_ROOT}/dataset_dir_original/"
DATASET_PROCESSED_ROOT="${DATASET_ROOT}/processed/"

DATASET_PROCESSED_CUELESS_TOP="${DATASET_PROCESSED_ROOT}/cueless/"
DATASET_PROCESSED_CUELESS="${DATASET_PROCESSED_CUELESS_TOP}/cueless_EEG_subject_identification/Dataset/derivatives/preprocessed_eeg"

PRETRAINED_WEIGHTS="./CBraMod/pretrained_weights/pretrained_weights.pth"
MODEL_WEIGHTS_ROOT="./model_weights/cueless/"

SPLIT_CONFIG="./configs/cueless_dataset_default.yaml"

RESULTS_DIR="./results/CBraMod/cueless/lora"

for seed in 3407 8888 0 1 2 
do
    echo "Processing seed: $seed"
    python CBraMod/finetune_main.py \
        --epochs 50 \
        --cuda 0 \
        \
        --batch_size 32 \
        --lr 5e-4\
        --weight_decay 5e-2 \
        --dropout 0.1 \
        \
        --downstream_dataset cueless \
        --datasets_dir ${DATASET_PROCESSED_CUELESS} \
        --num_of_classes 5 \
        --split_config ${SPLIT_CONFIG} \
        --use_lora False \
        --return_test_results True \
        \
        --model_dir ${MODEL_WEIGHTS_ROOT} \
        --use_pretrained_weights True \
        --foundation_dir ${PRETRAINED_WEIGHTS} \
        --classifier all_patch_reps \
        --pretext None \
        --results_dir ${RESULTS_DIR}
done

echo "All subjects processed!"