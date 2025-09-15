DATASET_ROOT="/work/projects/project02629/datasets/"
DATASET_ORIGINAL_ROOT="${DATASET_ROOT}/dataset_dir_original/"
DATASET_PROCESSED_ROOT="${DATASET_ROOT}/processed/"

DATASET_PROCESSED_CUELESS_TOP="${DATASET_PROCESSED_ROOT}/cueless/"
DATASET_PROCESSED_CUELESS="${DATASET_PROCESSED_CUELESS_TOP}/cueless_EEG_subject_identification/Dataset/derivatives/preprocessed_eeg"

PRETRAINED_WEIGHTS="/work/projects/project02629/codes/B2T-TTT/BIOT/pretrained-models/EEG-SHHS+PREST-18-channels.ckpt"
# MODEL_WEIGHTS="/work/projects/project02629/codes/B2T-TTT/model_weights/BCIC2020-3/epoch36_acc_0.50133_kappa_0.37667_f1_0.50059.pth"
MODEL_WEIGHTS_ROOT="./model_weights/BIOT/cueless/"


python BIOT/run_multiclass_supervised.py \
    --dataset cueless \
    --epochs 100 \
    --lr 5e-4 \
    --weight_decay 1e-5 \
    --in_channels 18 \
    --downstream_chs 30 \
    --sampling_rate 200 \
    --token_size 200 \
    --hop_length 200 \
    --sample_length 3 \
    --batch_size 32 \
    --split_by session \
    --task word_pred \
    --model BIOT \
    --n_classes 5 \
    --pretrain_model_path ${PRETRAINED_WEIGHTS} \
    \
    --datasets_dir ${DATASET_PROCESSED_CUELESS} \
    --model_dir ${MODEL_WEIGHTS_ROOT} \