DATASET_ROOT="/work/projects/project02629/datasets/"
DATASET_PROCESSED_ROOT="${DATASET_ROOT}/processed/"

DATASET_PROCESSED_SHU="${DATASET_PROCESSED_ROOT}/SHU/"

PRETRAINED_WEIGHTS="./model_weights/epoch5_acc_0.61534_pr_0.66480_roc_0.67688.pth"

# echo "Testing SHU-MI with source"
# python test_time_main.py \
#     --test_time_method source \
#     --batch_size 64 \
#     \
#     --downstream_dataset SHU-MI \
#     --datasets_dir ${DATASET_PROCESSED_SHU} \
#     --use_finetuned_weights True \
#     --foundation_dir ${PRETRAINED_WEIGHTS} \

cd /work/projects/project02629/tta
export PYTHONPATH=/work/projects/project02629/tta/CBraMod:$PYTHONPATH

echo "Testing SHU-MI with tent"
python test_time_main.py \
    --test_time_method tent \
    --batch_size 16 \
    --lr 3e-4 \
    --weight_decay 5e-2 \
    --steps 15 \
    \
    --downstream_dataset SHU-MI \
    --datasets_dir ${DATASET_PROCESSED_SHU} \
    --use_finetuned_weights True \
    --foundation_dir ${PRETRAINED_WEIGHTS} \

