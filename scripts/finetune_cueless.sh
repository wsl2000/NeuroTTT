DATASET_ROOT="/work/projects/project02629/datasets/"
DATASET_ORIGINAL_ROOT="${DATASET_ROOT}/dataset_dir_original/"
DATASET_PROCESSED_ROOT="${DATASET_ROOT}/processed/"

DATASET_PROCESSED_CUELESS_TOP="${DATASET_PROCESSED_ROOT}/cueless/"
DATASET_PROCESSED_CUELESS="${DATASET_PROCESSED_CUELESS_TOP}/cueless_EEG_subject_identification/Dataset/derivatives/preprocessed_eeg"

PRETRAINED_WEIGHTS="./CBraMod/pretrained_weights/pretrained_weights.pth"
MODEL_WEIGHTS_ROOT="./model_weights/cueless/"

SPLIT_CONFIG="./configs/cueless_dataset_test_sess_val_trial.yaml"

for test_subject in {1..5}
do
echo "Processing subject: $test_subject"
# finetune by session
python CBraMod/finetune_main.py \
    --epochs 50 \
    --cuda 0 \
    \
    --batch_size 64 \
    --lr 1e-4 \
    --weight_decay 5e-2 \
    --dropout 0.1 \
    \
    --downstream_dataset cueless \
    --datasets_dir ${DATASET_PROCESSED_CUELESS} \
    --num_of_classes 5 \
    --split_config ${SPLIT_CONFIG} \
    --test_split ${test_subject} \
    \
    --model_dir ${MODEL_WEIGHTS_ROOT} \
    --use_pretrained_weights True \
    --foundation_dir ${PRETRAINED_WEIGHTS} \
    --classifier all_patch_reps \
    --pretext all \
    --results_dir "./results/cueless/" \
    --return_test_results True
done


echo "All subjects processed!"