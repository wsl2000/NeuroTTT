<div align="center">

# NeuroTTT

_Bridging Pretrain–Downstream Task Misalignment in EEG Foundation Models via Test-Time Training_

</div>

<div align="center">
<img src="figure/PPL.png" style="width: 95%;" />
</div>

We propose NeuroTTT: a domain-specific self-supervised fine-tuning paradigm that augments the foundation model with task-relevant self-supervised objectives, aligning latent representations to important EEG features without requiring additional labeled data. And incorporate test-time training (TTT) at inference, we perform (i) self-supervised test-time training on individual unlabeled test samples and (ii) prediction entropy minimization (Tent), which updates only normalization statistics to continually calibrate the model to each new input on the fly.

<p align="center">
     🔨&nbsp;<a href="#-setup">Setup</a>
    | 👇&nbsp;<a href="#-pretrain">Pretrain</a>
    | ✏&nbsp;<a href="#-finetune">Finetune</a>
    | 🔗&nbsp;<a href="#-citation">Citation</a>
</p>


## 🔨 Setup

1. Install `uv`.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

2. Init the enviroment.

```bash
bash init_env.sh
```

3. Activate the enviroment.
```bash
source .venv/bin/activate
```

4. Deactivate the enviroment.
```bash
deactivate
```

## 👇 Pretrain

Here we use CBraMod as the example. The original CBraMod repository is here: [CBraMod](https://github.com/wjq-learning/CBraMod).

## ✏ Finetune

1. You can fine-tune the pretrained CBraMod on [BCIC2020-3](https://osf.io/pq7vb/) downstream dataset using the following example script:

```python
PRETRAINED_WEIGHTS="./CBraMod/pretrained_weights/pretrained_weights.pth"
MODEL_WEIGHTS_ROOT="./model_weights/BCIC2020-3/"
SPLIT_CONFIG="./configs/speech_dataset_default.yaml"

python CBraMod/finetune_main.py \
    --epochs 50 \
    --cuda 0 \
    --seed 8888 \
    --batch_size 64 \
    --lr 5e-4 \
    --split_config ${SPLIT_CONFIG} \
    --multi_lr 0 \
    --weight_decay 5e-2 \
    --dropout 0.1 \
    \
    --downstream_dataset BCIC2020-3 \
    --datasets_dir ${DATASET_PROCESSED_SPEECH} \
    --num_of_classes 5 \
    --model_dir ${MODEL_WEIGHTS_ROOT} \
    --use_pretrained_weights True \
    --foundation_dir ${PRETRAINED_WEIGHTS} \
    --classifier all_patch_reps \
    --pretext none
```

2. You can fine-tune the pretrained CBraMod on [MentalArithmetic](https://physionet.org/content/eegmat/1.0.0/) dataset using the following example script:

```python
PRETRAINED_WEIGHTS="./CBraMod/pretrained_weights/pretrained_weights.pth"
MODEL_WEIGHTS_ROOT="./model_weights/MentalArithmetic/"

python CBraMod/finetune_main.py \
    --epochs 20 \
    --cuda 0 \
    --seed 1406 \
    \
    --batch_size 64 \
    --lr 1e-4 \
    --weight_decay 5e-2 \
    --dropout 0.1 \
    \
    --downstream_dataset MentalArithmetic \
    --datasets_dir ${DATASET_PROCESSED_MentalArithmetic} \
    --num_of_classes 2 \
    --model_dir ${MODEL_WEIGHTS_ROOT} \
    --use_pretrained_weights True \
    --foundation_dir ${PRETRAINED_WEIGHTS} \
    --pretext all \
    --pretext_weight_channel 0.2 \
    --pretext_weight_band 0.1
```

3. You can fine-tune the pretrained CBraMod on [BCICIV2a](https://www.bbci.de/competition/iv/) dataset using the following example script:

```python
PRETRAINED_WEIGHTS="./CBraMod/pretrained_weights/pretrained_weights.pth"
MODEL_WEIGHTS_ROOT="./model_weights/BCICIV2a/"
SPLIT_CONFIG="./configs/speech_dataset_default.yaml"

python CBraMod/finetune_main.py \
    --epochs 20 \
    --cuda 0 \
    --seed 0 \
    --batch_size 64 \
    --lr 5e-4 \
    --split_config ${SPLIT_CONFIG} \
    --multi_lr 0 \
    --weight_decay 5e-2 \
    --dropout 0.1 \
    \
    --downstream_dataset BCIC-IV-2a \
    --datasets_dir ${DATASET_PROCESSED_SPEECH} \
    --num_of_classes 4 \
    --model_dir ${MODEL_WEIGHTS_ROOT} \
    --use_pretrained_weights True \
    --foundation_dir ${PRETRAINED_WEIGHTS} \
    --classifier all_patch_reps_onelayer \
    --pretext all \
    --pretext_weight_band 0.2 \
    --pretext_weight_temporal 0.6
```


## 🔗 Citation