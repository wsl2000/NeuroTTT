DATASET_ROOT="/home/ydeng/datasets"
DATASET_PROCESSED_ROOT="${DATASET_ROOT}/processed"

DATASET_PROCESSED_SHU="${DATASET_PROCESSED_ROOT}/SHU-MI"

PRETRAINED_WEIGHTS="./model_weights/shu/reverse/epoch3_acc_0.60235_pr_0.67655_roc_0.68582.pth"

# echo "Testing SHU-MI with source"
# python test_time_main.py \
#     --test_time_method source \
#     --batch_size 64 \
#     \
#     --downstream_dataset SHU-MI \
#     --datasets_dir ${DATASET_PROCESSED_SHU} \
#     --use_finetuned_weights True \
#     --foundation_dir ${PRETRAINED_WEIGHTS} \

cd /home/ydeng/code/B2T-TTT
export PYTHONPATH=/home/ydeng/code/B2T-TTT/CBraMod:$PYTHONPATH

echo "Testing SHU-MI with tent"
python tta_main.py \
    --test_time_method tent \
    --batch_size 16 \
    --lr 3e-4 \
    --weight_decay 5e-2 \
    --steps 5 \
    \
    --downstream_dataset SHU-MI \
    --datasets_dir ${DATASET_PROCESSED_SHU} \
    --use_finetuned_weights True \
    --foundation_dir ${PRETRAINED_WEIGHTS} \

