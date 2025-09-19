import os
import argparse
import pickle
import re
import yaml
import sys
import json
sys.path.insert(0, os.path.abspath("/work/projects/project02629/codes/B2T-TTT/CBraMod"))

import torch
from tqdm import tqdm
import numpy as np
import torch.nn as nn

import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.strategies import DDPStrategy
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
from pyhealth.metrics import multiclass_metrics_fn
from CBraMod.datasets import speech_dataset
from CBraMod.datasets import cueless_dataset
from CBraMod.datasets.config import SplitConfig

from peft import AdaLoraConfig, get_peft_model

from model import (
    SPaRCNet,
    ContraWR,
    CNNTransformer,
    FFCL,
    STTransformer,
    BIOTClassifier,
    Conv1dWithConstraint,
    ChannelLinear,
)
from BIOT.utils import SaveBestStateDict, TUEVLoader, HARLoader, update_collate_fn_for_biot

class SequentialWrapper(nn.Module):
    """包装 nn.Sequential 以支持关键字参数"""
    def __init__(self, sequential_model):
        super().__init__()
        self.sequential = sequential_model
    
    def forward(self, *args, **kwargs):
        # 从位置参数或关键字参数中获取输入
        if args:
            x = args[0]
        elif 'input_ids' in kwargs:
            x = kwargs['input_ids']
        else:
            raise ValueError("No input provided. Expected positional argument or 'input_ids' in kwargs.")
        
        return self.sequential(x)

class LitModel_finetune(pl.LightningModule):
    def __init__(self, args, model):
        super().__init__()
        self.args = args
        self.model = model

    def training_step(self, batch, batch_idx): 
        X, y = batch
        prod = self.model(X)
        loss = nn.CrossEntropyLoss()(prod, y)
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        X, y = batch
        with torch.no_grad():
            convScore = self.model(X)
            step_result = convScore.cpu().numpy()
            step_gt = y.cpu().numpy()
        return step_result, step_gt

    def validation_epoch_end(self, val_step_outputs):
        result = []
        gt = np.array([])
        for out in val_step_outputs:
            result.append(out[0])
            gt = np.append(gt, out[1])

        result = np.concatenate(result, axis=0)
        result = multiclass_metrics_fn(
            gt, result, metrics=["accuracy", "cohen_kappa", "f1_weighted"]
        )
        self.log("val_acc", result["accuracy"], sync_dist=True)
        self.log("val_cohen", result["cohen_kappa"], sync_dist=True)
        self.log("val_f1", result["f1_weighted"], sync_dist=True)
        print(result)

    def test_step(self, batch, batch_idx):
        X, y = batch
        with torch.no_grad():
            convScore = self.model(X)
            step_result = convScore.cpu().numpy()
            step_gt = y.cpu().numpy()
        return step_result, step_gt

    def test_epoch_end(self, test_step_outputs):
        result = []
        gt = np.array([])
        for out in test_step_outputs:
            result.append(out[0])
            gt = np.append(gt, out[1])

        result = np.concatenate(result, axis=0)
        result = multiclass_metrics_fn(
            gt, result, metrics=["accuracy", "cohen_kappa", "f1_weighted"]
        )
        self.log("test_acc", result["accuracy"], sync_dist=True)
        self.log("test_cohen", result["cohen_kappa"], sync_dist=True)
        self.log("test_f1", result["f1_weighted"], sync_dist=True)

        return result

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.args.lr,
            weight_decay=self.args.weight_decay,
        )

        return [optimizer]  # , [scheduler]


def prepare_TUEV_dataloader(args):
    # set random seed
    seed = 4523
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    root = "/srv/local/data/TUH/tuh_eeg_events/v2.0.0/edf"

    train_files = os.listdir(os.path.join(root, "processed_train"))
    train_sub = list(set([f.split("_")[0] for f in train_files]))
    print("train sub", len(train_sub))
    test_files = os.listdir(os.path.join(root, "processed_eval"))

    val_sub = np.random.choice(train_sub, size=int(
        len(train_sub) * 0.1), replace=False)
    train_sub = list(set(train_sub) - set(val_sub))
    val_files = [f for f in train_files if f.split("_")[0] in val_sub]
    train_files = [f for f in train_files if f.split("_")[0] in train_sub]

    # prepare training and test data loader
    train_loader = torch.utils.data.DataLoader(
        TUEVLoader(
            os.path.join(
                root, "processed_train"), train_files, args.sampling_rate
        ),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        persistent_workers=True,
    )
    test_loader = torch.utils.data.DataLoader(
        TUEVLoader(
            os.path.join(
                root, "processed_eval"), test_files, args.sampling_rate
        ),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        persistent_workers=True,
    )
    val_loader = torch.utils.data.DataLoader(
        TUEVLoader(
            os.path.join(
                root, "processed_train"), val_files, args.sampling_rate
        ),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        persistent_workers=True,
    )
    print(len(train_files), len(val_files), len(test_files))
    print(len(train_loader), len(val_loader), len(test_loader))
    return train_loader, test_loader, val_loader


def prepare_HAR_dataloader(args):
    # set random seed
    seed = 12345
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    root = "/srv/local/data/HAR/processed/"

    train_files = os.listdir(os.path.join(root, "train"))
    test_files = os.listdir(os.path.join(root, "test"))
    val_files = os.listdir(os.path.join(root, "val"))

    # prepare training and test data loader
    train_loader = torch.utils.data.DataLoader(
        HARLoader(os.path.join(root, "train"),
                  train_files, args.sampling_rate),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        persistent_workers=True,
    )
    test_loader = torch.utils.data.DataLoader(
        HARLoader(os.path.join(root, "test"), test_files, args.sampling_rate),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        persistent_workers=True,
    )
    val_loader = torch.utils.data.DataLoader(
        HARLoader(os.path.join(root, "val"), val_files, args.sampling_rate),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        persistent_workers=True,
    )
    print(len(train_files), len(val_files), len(test_files))
    print(len(train_loader), len(val_loader), len(test_loader))
    return train_loader, test_loader, val_loader


def prepare_BCIC2020_dataloader(args):
    seed = args.seed
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    config = yaml.safe_load(open(args.split_config, "r"))
    config = SplitConfig(**config)
    load_dataset = speech_dataset.LoadDataset(args)
    data_loader = load_dataset.get_data_loader(config)

    load_dataset = update_collate_fn_for_biot(data_loader)

    return load_dataset['train'], load_dataset['val'], load_dataset['test']


def prepare_cueless_dataloader(args):
    seed = args.seed
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    dataloader = cueless_dataset.LoadDataset(args)
    load_dataset = dataloader.get_data_loader(args.split_by, args.task) # TODO: config

    load_dataset = update_collate_fn_for_biot(load_dataset)

    return load_dataset['train'], load_dataset['val'], load_dataset['test']



def supervised(args):
    # get data loaders
    if args.dataset == "TUEV":
        train_loader, test_loader, val_loader = prepare_TUEV_dataloader(args)
    if args.dataset == "BCIC2020-3":
        train_loader, test_loader, val_loader = prepare_BCIC2020_dataloader(args)
    elif args.dataset == "cueless":
        train_loader, test_loader, val_loader = prepare_cueless_dataloader(args)
    else:
        raise NotImplementedError(f"Dataset {args.dataset} not supported")

    # define the model
    if args.model == "SPaRCNet":
        model = SPaRCNet(
            in_channels=args.in_channels,
            sample_length=int(args.sample_length * args.sampling_rate),
            n_classes=args.n_classes,
            block_layers=4,
            growth_rate=16,
            bn_size=16,
            drop_rate=0.5,
            conv_bias=True,
            batch_norm=True,
        )

    elif args.model == "ContraWR":
        model = ContraWR(
            in_channels=args.in_channels,
            n_classes=args.n_classes,
            fft=args.token_size,
            steps=args.hop_length // 5,
        )

    elif args.model == "CNNTransformer":
        model = CNNTransformer(
            in_channels=args.in_channels,
            n_classes=args.n_classes,
            fft=args.sampling_rate,
            steps=args.hop_length // 5,
            dropout=0.2,
            nhead=4,
            emb_size=256,
            n_segments=4 if args.dataset == "HAR" else 5,
        )

    elif args.model == "FFCL":
        model = FFCL(
            in_channels=args.in_channels,
            n_classes=args.n_classes,
            fft=args.token_size,
            steps=args.hop_length // 5,
            sample_length=int(args.sample_length * args.sampling_rate),
            shrink_steps=16 if args.dataset == "HAR" else 20,
        )

    elif args.model == "STTransformer":
        model = STTransformer(
            emb_size=256,
            depth=4,
            n_classes=args.n_classes,
            channel_legnth=int(
                args.sampling_rate * args.sample_length
            ),  # (sampling_rate * duration)
            n_channels=args.in_channels,
        )

    elif args.model == "BIOT":
        # model = BIOTClassifier(
        #     n_classes=args.n_classes,
        #     # set the n_channels according to the pretrained model if necessary
        #     n_channels=args.in_channels,
        #     n_fft=args.token_size,
        #     hop_length=args.hop_length,
        # )
        # if args.pretrain_model_path and (args.sampling_rate == 200):
        #     model.biot.load_state_dict(torch.load(args.pretrain_model_path))
        #     print(f"load pretrain model from {args.pretrain_model_path}")

        chan_conv = Conv1dWithConstraint(
            in_channels=args.downstream_chs,
            out_channels=args.in_channels,
            kernel_size=1,
            bias=False,
            max_norm=1.0,
        )

        chan_map = ChannelLinear(
            in_channels=args.downstream_chs,
            out_channels=args.in_channels,
            bias=False,
        )

        biot = BIOTClassifier(
            n_classes=args.n_classes,
            n_channels=args.in_channels,
            n_fft=args.token_size,
            hop_length=args.hop_length,
        )
        model = nn.Sequential(chan_conv, biot)
        # 包装 Sequential 模型以支持 LoRA
        model = SequentialWrapper(model)
        if args.pretrain_model_path and (args.sampling_rate == 200):
            model.sequential[1].biot.load_state_dict(torch.load(args.pretrain_model_path))
            print(f"load pretrain model from {args.pretrain_model_path}")
    else:
        raise NotImplementedError
    lightning_model = LitModel_finetune(args, model)

    if args.use_lora:
            # 所有能想到的可能包含权重矩阵的模块名关键词
            # Define the updated pattern
            pattern = re.compile(
                r".*(to_q|to_k|to_v)$"
            )

            # for name, module in model.named_modules():
            #     print(name, module.__class__.__name__)
            # for name, param in model.named_parameters():
            #     print(name, param.shape)
            # raise
            def find_supported_modules(model):
                supported = []

                # 遍历所有 module
                for name, module in model.named_modules():
                    if pattern.search(name):
                        supported.append(name)
                return supported

            target_modules = find_supported_modules(lightning_model.model)

            print("Supported target module names:", target_modules)

            # Calculate total_step
            total_step = len(train_loader) * args.epochs  # len(train_loader) gives the number of batches per epoch
            print (f'Total training steps: {total_step}')

            lora_cfg = AdaLoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                target_modules=target_modules,   # list[str]
                bias="none",
                task_type="FEATURE_EXTRACTION",
                total_step=total_step,
                #modules_to_save=['cls_block']
            )
            # 对 lightning_model 中的模型应用 LoRA
            lightning_model.model = get_peft_model(lightning_model.model, lora_cfg) 
            
            # 更新 model 引用以保持一致性
            model = lightning_model.model

            model.print_trainable_parameters()  # PEFT helper
            
            # # 验证 LoRA 是否正确应用
            # print("LoRA modules found:")
            # for name, module in model.named_modules():
            #     if 'lora_' in name:
            #         print(f"  {name}: {type(module)}")
            
            # # 验证可训练参数中是否包含 LoRA 参数
            # lora_params = 0
            # for name, param in model.named_parameters():
            #     if 'lora_' in name and param.requires_grad:
            #         lora_params += param.numel()
            # print(f"LoRA parameters: {lora_params:,}")
            
    backbone_params, other_params = [], []
    
    for name, p in model.named_parameters():
        if "backbone" in name:
            if "lora_" in name:
                p.requires_grad = True
            elif args.frozen:                 
                p.requires_grad = False
            else:
                p.requires_grad = True
            backbone_params.append(p)
        else:
            other_params.append(p)

    trainable = [p for p in model.parameters() if p.requires_grad]
    total = sum(p.numel() for p in model.parameters())
    trainable_count = sum(p.numel() for p in trainable)
    print(f"trainable: {trainable_count:,} / {total:,}")

    # logger and callbacks
    version = f"{args.dataset}-{args.model}-{args.lr}-{args.batch_size}-{args.sampling_rate}-{args.token_size}-{args.hop_length}"
    logger = TensorBoardLogger(
        save_dir="./",
        version=version,
        name="log",
    )
    early_stop_callback = EarlyStopping(
        monitor="val_cohen", patience=5, verbose=False, mode="max"
    )

    # save_best_cb = SaveBestStateDict(
    #     dirpath=args.model_dir,          # 保存目录
    #     monitor="val_cohen",             # 例如用你现在早停监控的 val_cohen
    #     mode="max",
    #     filename_tpl="epoch{epoch}_acc_{acc:.5f}_kappa_{kappa:.5f}_f1_{f1:.5f}.pth"
    # )
  
    trainer = pl.Trainer(
        devices=[0],
        accelerator="gpu",
        strategy=DDPStrategy(find_unused_parameters=False),
        auto_select_gpus=True,
        benchmark=True,
        enable_checkpointing=True,
        logger=logger,
        max_epochs=args.epochs,
        callbacks=[early_stop_callback],
    )

    print("Training Start!")
    # train the model
    trainer.fit(
        lightning_model, train_dataloaders=train_loader, val_dataloaders=val_loader
    )

    # test the model
    pretrain_result = trainer.test(
        model=lightning_model, ckpt_path="best", dataloaders=test_loader
    )[0]

    if args.return_test_results:
        path = args.results_dir + "/test_result.json"
        os.makedirs(args.results_dir, exist_ok=True)
        # Create result dictionary
        result = {
            "acc": float(pretrain_result['test_acc']),
            "kappa": float(pretrain_result['test_cohen']),
            "f1": float(pretrain_result['test_f1']),
        }
        with open(path, 'a') as f:
            f.write(json.dumps(result) + '\n')

    print(pretrain_result)

def str2bool(v):
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100,
                        help="number of epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="learning rate")
    parser.add_argument("--weight_decay", type=float,
                        default=1e-5, help="weight decay")
    parser.add_argument("--batch_size", type=int,
                        default=512, help="batch size")
    parser.add_argument("--num_workers", type=int,
                        default=32, help="number of workers")
    parser.add_argument('--seed', type=int, default=3407, help='random seed')
    parser.add_argument("--dataset", type=str, default="TUAB", help="dataset")
    parser.add_argument('--split_config', type=str, help='split_config')
    parser.add_argument('--task', type=str, default='word_pred', help='[word_pred, subj_pred]') # only for cueless
    parser.add_argument(
        "--model", type=str, default="SPaRCNet", help="which supervised model to use"
    )
    parser.add_argument(
        "--in_channels", type=int, default=12, help="number of input channels"
    )
    parser.add_argument("--downstream_chs", type=int,
                        default=306, help="number of input channels for downstream dataset")
    parser.add_argument(
        "--sample_length", type=float, default=10, help="length (s) of sample"
    )
    parser.add_argument(
        "--n_classes", type=int, default=1, help="number of output classes"
    )
    parser.add_argument(
        "--sampling_rate", type=int, default=200, help="sampling rate (r)"
    )
    parser.add_argument("--token_size", type=int,
                        default=200, help="token size (t)")
    parser.add_argument(
        "--hop_length", type=int, default=100, help="token hop length (t - p)"
    )
    parser.add_argument(
        "--pretrain_model_path", type=str, default="", help="pretrained model path"
    )

    # loRA parameters
    parser.add_argument('--use_lora', type=str2bool, default=False, help='use_lora')
    parser.add_argument('--lora_r', type=int, default=8, help='lora_r')
    parser.add_argument('--lora_alpha', type=int, default=32, help='lora_alpha')
    parser.add_argument('--lora_dropout', type=float, default=0.05, help='lora_dropout')
    parser.add_argument('--lora_targets', type=list, default=["linear1","linear2", "patch_embedding.spectral_proj.0",], help='lora_targets')



    # for BCIC2020-3
    parser.add_argument("--datasets_dir", type=str, required=True, help="datasets_dir")
    parser.add_argument("--model_dir", type=str, default="./model_dir", help="model_dir")
    parser.add_argument('--frozen', type=str2bool, default=False, help='frozen the backbone or not')
    parser.add_argument('--return_test_results', type=str2bool, default=True, help='return_test_results')
    parser.add_argument("--results_dir", type=str, default="./results", help="results_dir")

    args = parser.parse_args()
    print(args)

    supervised(args)
