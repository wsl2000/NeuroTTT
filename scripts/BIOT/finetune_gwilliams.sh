# bug: in_channels (required 16/18, given 306)
# bug: sampling_rate (required 250, given 200) is it okay?

# num_of_classes: 1 (binary classification)

DATASET_ROOT="/home/ydeng/datasets/"
DATASET_PROCESSED_ROOT="${DATASET_ROOT}/processed/"
DATASET_PROCESSED_GWILLIAMS="${DATASET_PROCESSED_ROOT}/Gwilliams/"
PRETRAINED_MODEL_ROOT="BIOT/pretrained-models/"

python BIOT/run_binary_supervised.py \
    --dataset Gwilliams \
    --in_channels 18 \
    --downstream_chs 208 \
    --sampling_rate 200 \
    --token_size 200 \
    --hop_length 200 \
    --sample_length 10 \
    --batch_size 64 \
    --model BIOT \
    --n_classes 1 \
    --pretrain_model_path ${PRETRAINED_MODEL_ROOT}/EEG-SHHS+PREST-18-channels.ckpt \
    \
    --datasets_dir ${DATASET_PROCESSED_GWILLIAMS} \
    --dataset_config the-brains-bitter-lesson/datasets.yaml \
    --task speech \
    --sample_duration 2 \