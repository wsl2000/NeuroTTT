# bug: in_channels (required 16/18, given 306)
# bug: sampling_rate (required 250, given 200) is it okay?

DATASET_ROOT="/work/projects/project02629/datasets"

DATASET_ORIGINAL_ROOT="${DATASET_ROOT}/dataset_dir_original/"
DATASET_PROCESSED_ROOT="${DATASET_ROOT}/processed/"

DATASET_ORIGINAL_SPEECH="${DATASET_ORIGINAL_ROOT}BCIC2020-3/"
DATASET_PROCESSED_SPEECH="${DATASET_PROCESSED_ROOT}BCIC2020-3/processed/"

PRETRAINED_WEIGHTS="/work/projects/project02629/codes/B2T-TTT/BIOT/pretrained-models/EEG-SHHS+PREST-18-channels.ckpt"
# MODEL_WEIGHTS="/work/projects/project02629/codes/B2T-TTT/model_weights/BCIC2020-3/epoch36_acc_0.50133_kappa_0.37667_f1_0.50059.pth"
MODEL_WEIGHTS_ROOT="./model_weights/BIOT/BCIC2020-3/"

SPLIT_CONFIG="/work/projects/project02629/codes/B2T-TTT/configs/speech_dataset_default.yaml"

RESULTS_DIR="./results/BIOT/BCIC2020-3"

for seed in 3407 8888 0 1 2; do
    echo "Processing seed: $seed"
    python BIOT/run_multiclass_supervised.py \
        --dataset BCIC2020-3 \
        --epochs 50 \
        --lr 5e-4 \
        --weight_decay 1e-5 \
        --use_lora False \
        --seed $seed \
        --in_channels 18 \
        --downstream_chs 64 \
        --sampling_rate 200 \
        --token_size 200 \
        --hop_length 200 \
        --sample_length 3 \
        --batch_size 32 \
        --model BIOT \
        --n_classes 5 \
        --pretrain_model_path ${PRETRAINED_WEIGHTS} \
        --split_config ${SPLIT_CONFIG} \
        --datasets_dir ${DATASET_PROCESSED_SPEECH} \
        --model_dir ${MODEL_WEIGHTS_ROOT} \
        --return_test_results True \
        --results_dir ${RESULTS_DIR}
done
echo "All subjects processed!"