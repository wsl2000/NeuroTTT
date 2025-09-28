<div align="center">

# NeuroTTT

_Bridging Pretrain–Downstream Task Misalignment in EEG Foundation Models via Test-Time Training_

</div>

<div align="center">
<img src="figure/PPL.png" style="width: 95%;" />
</div>

We propose NeuroTTT: a domain-specific self-supervised fine-tuning paradigm that augments the foundation model with task-relevant self-supervised objectives, aligning latent representations to important EEG features without requiring additional labeled data. And incorporate test-time training (TTT) at inference, we perform (i) self-supervised test-time training on individual unlabeled test samples and (ii) prediction entropy minimization (Tent), which updates only normalization statistics to continually calibrate the model to each new input on the fly.

<p align="center">
    | 🔨&nbsp;<a href="#-setup">Setup</a>
    | 🚢&nbsp;<a href="#-pretrain">Pretrain</a>
    | ⛵&nbsp;<a href="#-finetune">Finetune</a>
    | 🚀&nbsp;<a href="#-quick-start">Quick Start</a>
    | 🔗&nbsp;<a href="#-citation">Citation</a>
</p>


## Setup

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

## 🚢 Pretrain


## ⛵ Finetune


## 🚀 Quick Start


## 🔗 Citation