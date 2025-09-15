import pickle
import torch
import numpy as np
import torch.nn.functional as F
import os
from scipy.signal import resample
from scipy.signal import butter, iirnotch, filtfilt
from scipy.interpolate import interp1d
from scipy.signal import butter, lfilter

import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '../the-brains-bitter-lesson'))
from data.dataset import ProbingDataset, PaddingCollator

from torch.utils.data import Dataset, DataLoader
import numpy as np
import re
import lmdb
import pickle

import os
import math
import pytorch_lightning as pl
import torch

class TUABLoader(torch.utils.data.Dataset):
    def __init__(self, root, files, sampling_rate=200):
        self.root = root
        self.files = files
        self.default_rate = 200
        self.sampling_rate = sampling_rate

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        sample = pickle.load(open(os.path.join(self.root, self.files[index]), "rb"))
        X = sample["X"]
        # from default 200Hz to ?
        if self.sampling_rate != self.default_rate:
            X = resample(X, 10 * self.sampling_rate, axis=-1)
        X = X / (
            np.quantile(np.abs(X), q=0.95, method="linear", axis=-1, keepdims=True)
            + 1e-8
        )
        Y = sample["y"]
        X = torch.FloatTensor(X)
        return X, Y


class CHBMITLoader(torch.utils.data.Dataset):
    def __init__(self, root, files, sampling_rate=200):
        self.root = root
        self.files = files
        self.default_rate = 256
        self.sampling_rate = sampling_rate

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        sample = pickle.load(open(os.path.join(self.root, self.files[index]), "rb"))
        X = sample["X"]
        # 2560 -> 2000, from 256Hz to ?
        if self.sampling_rate != self.default_rate:
            X = resample(X, 10 * self.sampling_rate, axis=-1)
        X = X / (
            np.quantile(np.abs(X), q=0.95, method="linear", axis=-1, keepdims=True)
            + 1e-8
        )
        Y = sample["y"]
        X = torch.FloatTensor(X)
        return X, Y


class PTBLoader(torch.utils.data.Dataset):
    def __init__(self, root, files, sampling_rate=500):
        self.root = root
        self.files = files
        self.default_rate = 500
        self.sampling_rate = sampling_rate

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        sample = pickle.load(open(os.path.join(self.root, self.files[index]), "rb"))
        X = sample["X"]
        if self.sampling_rate != self.default_rate:
            X = resample(X, self.freq * 5, axis=-1)
        X = X / (
            np.quantile(np.abs(X), q=0.95, method="linear", axis=-1, keepdims=True)
            + 1e-8
        )
        Y = sample["y"]
        X = torch.FloatTensor(X)
        return X, Y


class TUEVLoader(torch.utils.data.Dataset):
    def __init__(self, root, files, sampling_rate=200):
        self.root = root
        self.files = files
        self.default_rate = 256
        self.sampling_rate = sampling_rate

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        sample = pickle.load(open(os.path.join(self.root, self.files[index]), "rb"))
        X = sample["signal"]
        # 256 * 5 -> 1000, from 256Hz to ?
        if self.sampling_rate != self.default_rate:
            X = resample(X, 5 * self.sampling_rate, axis=-1)
        X = X / (
            np.quantile(np.abs(X), q=0.95, method="linear", axis=-1, keepdims=True)
            + 1e-8
        )
        Y = int(sample["label"][0] - 1)
        X = torch.FloatTensor(X)
        return X, Y


class HARLoader(torch.utils.data.Dataset):
    def __init__(self, dir, list_IDs, sampling_rate=50):
        self.list_IDs = list_IDs
        self.dir = dir
        self.label_map = ["1", "2", "3", "4", "5", "6"]
        self.default_rate = 50
        self.sampling_rate = sampling_rate

    def __len__(self):
        return len(self.list_IDs)

    def __getitem__(self, index):
        path = os.path.join(self.dir, self.list_IDs[index])
        sample = pickle.load(open(path, "rb"))
        X, y = sample["X"], self.label_map.index(sample["y"])
        if self.sampling_rate != self.default_rate:
            X = resample(X, int(2.56 * self.sampling_rate), axis=-1)
        X = X / (
            np.quantile(
                np.abs(X), q=0.95, interpolation="linear", axis=-1, keepdims=True
            )
            + 1e-8
        )
        return torch.FloatTensor(X), y

class BitterLessonProbingDatasetAdapter(ProbingDataset):
    # adopted from the-brains-bitter-lesson, ProbingDataset
    def __init__(self, dataset_name, datasets_config, split, task, sample_duration):
        super().__init__(dataset_name, datasets_config, split, task, sample_duration=sample_duration)
    
        
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, index):
        item = super().__getitem__(index)
        X,Y = item["meg"], item["label"]
        return X, Y


    """
        train_set = ProbingDataset(args.dataset_name, datasets_config, "train", args.task)
        val_set = ProbingDataset(args.dataset_name, datasets_config, "val", args.task)
        test_set = ProbingDataset(args.dataset_name, datasets_config, "test", args.task)
        
        collator = PaddingCollator(
            max_pad=constants.MAX_PAD,
        )

        train_loader = torch.utils.data.DataLoader(
            train_set,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            persistent_workers=True,
        )
    """

class UnsupervisedPretrainLoader(torch.utils.data.Dataset):
    def __init__(self, root_prest, root_shhs):

        # prest dataset
        self.root_prest = root_prest
        exception_files = ["319431_data.npy"]
        self.prest_list = list(
            filter(
                lambda x: ("data" in x) and (x not in exception_files),
                os.listdir(self.root_prest),
            )
        )

        PREST_LENGTH = 2000
        WINDOW_SIZE = 200

        print("(prest) unlabeled data size:", len(self.prest_list) * 16)
        self.prest_idx_all = np.arange(PREST_LENGTH // WINDOW_SIZE)
        self.prest_mask_idx_N = PREST_LENGTH // WINDOW_SIZE // 3

        SHHS_LENGTH = 6000
        # shhs dataset
        self.root_shhs = root_shhs
        self.shhs_list = os.listdir(self.root_shhs)
        print("(shhs) unlabeled data size:", len(self.shhs_list))
        self.shhs_idx_all = np.arange(SHHS_LENGTH // WINDOW_SIZE)
        self.shhs_mask_idx_N = SHHS_LENGTH // WINDOW_SIZE // 5

    def __len__(self):
        return len(self.prest_list) + len(self.shhs_list)

    def prest_load(self, index):
        sample_path = self.prest_list[index]
        # (16, 16, 2000), 10s
        samples = np.load(os.path.join(self.root_prest, sample_path)).astype("float32")

        # find all zeros or all 500 signals and then remove them
        samples_max = np.max(samples, axis=(1, 2))
        samples_min = np.min(samples, axis=(1, 2))
        valid = np.where((samples_max > 0) & (samples_min < 0))[0]
        valid = np.random.choice(valid, min(8, len(valid)), replace=False)
        samples = samples[valid]

        # normalize samples (remove the amplitude)
        samples = samples / (
            np.quantile(
                np.abs(samples), q=0.95, method="linear", axis=-1, keepdims=True
            )
            + 1e-8
        )
        samples = torch.FloatTensor(samples)
        return samples, 0

    def shhs_load(self, index):
        sample_path = self.shhs_list[index]
        # (2, 3750) sampled at 125
        sample = pickle.load(open(os.path.join(self.root_shhs, sample_path), "rb"))
        # (2, 6000) resample to 200
        samples = resample(sample, 6000, axis=-1)

        # normalize samples (remove the amplitude)
        samples = samples / (
            np.quantile(
                np.abs(samples), q=0.95, method="linear", axis=-1, keepdims=True
            )
            + 1e-8
        )
        # generate samples and targets and mask_indices
        samples = torch.FloatTensor(samples)

        return samples, 1

    def __getitem__(self, index):
        if index < len(self.prest_list):
            return self.prest_load(index)
        else:
            index = index - len(self.prest_list)
            return self.shhs_load(index)


def collate_fn_unsupervised_pretrain(batch):
    prest_samples, shhs_samples = [], []
    for sample, flag in batch:
        if flag == 0:
            prest_samples.append(sample)
        else:
            shhs_samples.append(sample)

    shhs_samples = torch.stack(shhs_samples, 0)
    if len(prest_samples) > 0:
        prest_samples = torch.cat(prest_samples, 0)
        return prest_samples, shhs_samples
    return 0, shhs_samples


class EEGSupervisedPretrainLoader(torch.utils.data.Dataset):
    def __init__(self, tuev_data, chb_mit_data, iiic_data, tuab_data):
        # for TUEV
        tuev_root, tuev_files = tuev_data
        self.tuev_root = tuev_root
        self.tuev_files = tuev_files
        self.tuev_size = len(self.tuev_files)

        # for CHB-MIT
        chb_mit_root, chb_mit_files = chb_mit_data
        self.chb_mit_root = chb_mit_root
        self.chb_mit_files = chb_mit_files
        self.chb_mit_size = len(self.chb_mit_files)

        # for IIIC seizure
        iiic_x, iiic_y = iiic_data
        self.iiic_x = iiic_x
        self.iiic_y = iiic_y
        self.iiic_size = len(self.iiic_x)

        # for TUAB
        tuab_root, tuab_files = tuab_data
        self.tuab_root = tuab_root
        self.tuab_files = tuab_files
        self.tuab_size = len(self.tuab_files)

    def __len__(self):
        return self.tuev_size + self.chb_mit_size + self.iiic_size + self.tuab_size

    def tuev_load(self, index):
        sample = pickle.load(
            open(os.path.join(self.tuev_root, self.tuev_files[index]), "rb")
        )
        X = sample["signal"]
        # 256 * 5 -> 1000
        X = resample(X, 1000, axis=-1)
        X = X / (
            np.quantile(np.abs(X), q=0.95, method="linear", axis=-1, keepdims=True)
            + 1e-8
        )
        Y = int(sample["label"][0] - 1)
        X = torch.FloatTensor(X)
        return X, Y, 0

    def chb_mit_load(self, index):
        sample = pickle.load(
            open(os.path.join(self.chb_mit_root, self.chb_mit_files[index]), "rb")
        )
        X = sample["X"]
        # 2560 -> 2000
        X = resample(X, 2000, axis=-1)
        X = X / (
            np.quantile(np.abs(X), q=0.95, method="linear", axis=-1, keepdims=True)
            + 1e-8
        )
        Y = sample["y"]
        X = torch.FloatTensor(X)
        return X, Y, 1

    def iiic_load(self, index):
        data = self.iiic_x[index]
        samples = torch.FloatTensor(data)
        samples = samples / (
            torch.quantile(torch.abs(samples), q=0.95, dim=-1, keepdim=True) + 1e-8
        )
        y = np.argmax(self.iiic_y[index])
        return samples, y, 2

    def tuab_load(self, index):
        sample = pickle.load(
            open(os.path.join(self.tuab_root, self.tuab_files[index]), "rb")
        )
        X = sample["X"]
        X = X / (
            np.quantile(np.abs(X), q=0.95, method="linear", axis=-1, keepdims=True)
            + 1e-8
        )
        Y = sample["y"]
        X = torch.FloatTensor(X)
        return X, Y, 3

    def __getitem__(self, index):
        if index < self.tuev_size:
            return self.tuev_load(index)
        elif index < self.tuev_size + self.chb_mit_size:
            index = index - self.tuev_size
            return self.chb_mit_load(index)
        elif index < self.tuev_size + self.chb_mit_size + self.iiic_size:
            index = index - self.tuev_size - self.chb_mit_size
            return self.iiic_load(index)
        elif (
            index < self.tuev_size + self.chb_mit_size + self.iiic_size + self.tuab_size
        ):
            index = index - self.tuev_size - self.chb_mit_size - self.iiic_size
            return self.tuab_load(index)
        else:
            raise ValueError("index out of range")


def collate_fn_supervised_pretrain(batch):
    tuev_samples, tuev_labels = [], []
    iiic_samples, iiic_labels = [], []
    chb_mit_samples, chb_mit_labels = [], []
    tuab_samples, tuab_labels = [], []

    for sample, labels, idx in batch:
        if idx == 0:
            tuev_samples.append(sample)
            tuev_labels.append(labels)
        elif idx == 1:
            iiic_samples.append(sample)
            iiic_labels.append(labels)
        elif idx == 2:
            chb_mit_samples.append(sample)
            chb_mit_labels.append(labels)
        elif idx == 3:
            tuab_samples.append(sample)
            tuab_labels.append(labels)
        else:
            raise ValueError("idx out of range")

    if len(tuev_samples) > 0:
        tuev_samples = torch.stack(tuev_samples)
        tuev_labels = torch.LongTensor(tuev_labels)
    if len(iiic_samples) > 0:
        iiic_samples = torch.stack(iiic_samples)
        iiic_labels = torch.LongTensor(iiic_labels)
    if len(chb_mit_samples) > 0:
        chb_mit_samples = torch.stack(chb_mit_samples)
        chb_mit_labels = torch.LongTensor(chb_mit_labels)
    if len(tuab_samples) > 0:
        tuab_samples = torch.stack(tuab_samples)
        tuab_labels = torch.LongTensor(tuab_labels)

    return (
        (tuev_samples, tuev_labels),
        (iiic_samples, iiic_labels),
        (chb_mit_samples, chb_mit_labels),
        (tuab_samples, tuab_labels),
    )


# define focal loss on binary classification
def focal_loss(y_hat, y, alpha=0.8, gamma=0.7):
    # y_hat: (N, 1)
    # y: (N, 1)
    # alpha: float
    # gamma: float
    y_hat = y_hat.view(-1, 1)
    y = y.view(-1, 1)
    # y_hat = torch.clamp(y_hat, -75, 75)
    p = torch.sigmoid(y_hat)
    loss = -alpha * (1 - p) ** gamma * y * torch.log(p) - (1 - alpha) * p**gamma * (
        1 - y
    ) * torch.log(1 - p)
    return loss.mean()


# define binary cross entropy loss
def BCE(y_hat, y):
    # y_hat: (N, 1)
    # y: (N, 1)
    y_hat = y_hat.view(-1, 1)
    y = y.view(-1, 1)
    loss = (
        -y * y_hat
        + torch.log(1 + torch.exp(-torch.abs(y_hat)))
        + torch.max(y_hat, torch.zeros_like(y_hat))
    )
    return loss.mean()


def to_tensor(array):
    return torch.from_numpy(array).float()

def extract_mode_from_key(key):
    # example: test-Data_Sample01-13
    mode = key.split('-')[0]
    return mode

def extract_subj_from_key(key):
    # example: test-Data_Sample01-13
    subj = key.split('-')[1][-2:]
    return int(subj)

class CustomDataset(Dataset):
    def __init__(
            self,
            data_dir,
            mode='train',
    ):
        super(CustomDataset, self).__init__()
        self.db = lmdb.open(data_dir, readonly=True, lock=False, readahead=True, meminit=False)
        with self.db.begin(write=False) as txn:
            self.keys = pickle.loads(txn.get('__keys__'.encode()))[mode]

    def __len__(self):
        return len((self.keys))

    def __getitem__(self, idx):
        key = self.keys[idx]
        with self.db.begin(write=False) as txn:
            pair = pickle.loads(txn.get(key.encode()))
        data = pair['sample']
        data = data.reshape(data.shape[0], -1)
        label = pair['label']
        # print(key)
        # print(data.shape)
        # print(label)
        return data/100, label

    def collate(self, batch):
        x_data = np.array([x[0] for x in batch])
        y_label = np.array([x[1] for x in batch])
        return to_tensor(x_data), to_tensor(y_label).long()

class CustomDatasetBySubj(Dataset):
    def __init__(self, data_dir, keys):
        self.db = lmdb.open(data_dir, readonly=True, lock=False, readahead=True, meminit=False)
        self.keys = keys
    
    def __len__(self):
        return len(self.keys)
    
    def __getitem__(self, idx):
        key = self.keys[idx]
        with self.db.begin(write=False) as txn:
            pair = pickle.loads(txn.get(key.encode()))
        data = pair['sample']
        label = pair['label']
        return data/100, label
    
    def collate(self, batch):
        x_data = np.array([x[0] for x in batch])
        y_label = np.array([x[1] for x in batch])
        return to_tensor(x_data), to_tensor(y_label).long()

#把有标签数据集包装成“无标签视图”
class UnlabeledWrapper(Dataset):
    def __init__(self, base_ds):
        self.base = base_ds
    def __len__(self):
        return len(self.base)
    def __getitem__(self, idx):
        x, _ = self.base[idx]   # 丢弃 label
        return x

    # 只拼接 x 的 collate（用于无标签训练）
    def collate_unlabeled(self, batch):
        # batch: List[x]，其中 x 是 numpy 数组或张量
        x_data = np.array(batch)
        return to_tensor(x_data)    # 返回仅包含 x 的张量

def update_collate_fn_for_biot(dataloaders: dict[str, DataLoader]):
    for split, dataloader in dataloaders.items():
        def collate_fn(batch):
            x_data = np.array([x.reshape(x.shape[0], -1) for x, _ in batch])
            y_label = np.array([y for _, y in batch])
            print(x_data.shape, y_label.shape)
            return torch.from_numpy(x_data).float(), torch.from_numpy(y_label).long()
        dataloader.collate_fn = collate_fn
    return dataloaders

class BCIC2020_3_LoadDataset(object):
    def __init__(self, params):
        self.params = params
        self.datasets_dir = params.datasets_dir

    def get_data_loaders_by_subj(self, config = None):
        if config is None:
            print("Using default config for subject split")
            config = {
                "train": range(1, 12), 
                "val": range(12, 14), 
                "test": range(14, 16)
            }

        db = lmdb.open(self.datasets_dir, readonly=True, lock=False, readahead=True, meminit=False)
        with db.begin(write=False) as txn:
            all_keys = pickle.loads(txn.get('__keys__'.encode()))
        all_keys = all_keys['train'] + all_keys['val'] + all_keys['test']

        for key in all_keys:
            mode = extract_mode_from_key(key)
            subj = extract_subj_from_key(key)
        
        new_train_keys = []
        new_val_keys = []
        new_test_keys = []
        for key in all_keys:
            mode = extract_mode_from_key(key)
            subj = extract_subj_from_key(key)
            if subj in config['train']:
                new_train_keys.append(key)
            elif subj in config['val']:
                new_val_keys.append(key)
            elif subj in config['test']:
                new_test_keys.append(key)

        new_train_set = CustomDatasetBySubj(self.datasets_dir, new_train_keys)
        new_val_set = CustomDatasetBySubj(self.datasets_dir, new_val_keys)
        new_test_set = CustomDatasetBySubj(self.datasets_dir, new_test_keys)

        print(len(new_train_set), len(new_val_set), len(new_test_set))

        data_loader = {
            'train': DataLoader(
                new_train_set,
                batch_size=self.params.batch_size,
                collate_fn=new_train_set.collate,
                shuffle=True,
            ),
            'val': DataLoader(
                new_val_set,
                batch_size=self.params.batch_size,
                collate_fn=new_val_set.collate,
                shuffle=False,
            ),
            'test': DataLoader(
                new_test_set,
                batch_size=self.params.batch_size,
                collate_fn=new_test_set.collate,
                shuffle=False,
            ),
        }
        return data_loader
    
    def get_data_loader(self, split_by : str = 'default', config : dict = None):
        """
        """
        if split_by == 'subject':
            print("Splitting by subject")
            return self.get_data_loaders_by_subj(config)
        
        train_set = CustomDataset(self.datasets_dir, mode='train')
        val_set = CustomDataset(self.datasets_dir, mode='val')
        test_set = CustomDataset(self.datasets_dir, mode='test')
        print(len(train_set), len(val_set), len(test_set))
        data_loader = {
            'train': DataLoader(
                train_set,
                batch_size=self.params.batch_size,
                collate_fn=train_set.collate,
                shuffle=True,
            ),
            'val': DataLoader(
                val_set,
                batch_size=self.params.batch_size,
                collate_fn=val_set.collate,
                shuffle=False,
            ),
            'test': DataLoader(
                test_set,
                batch_size=self.params.batch_size,
                collate_fn=test_set.collate,
                shuffle=False,
            ),
        }
        return data_loader


    def get_target_loaders(self, split_by : str = 'default'):
        # TODO: support splitting via subj ids
        # 目标域无标签训练：基于 train split，但抹掉标签
        if split_by != 'default':
            raise NotImplementedError(f"Splitting by {split_by} is not supported for speech dataset")

        target_train_set = UnlabeledWrapper(CustomDataset(self.datasets_dir, mode='train'))
        self.target_train_loader = DataLoader(
            target_train_set,
            batch_size=self.params.batch_size,
            collate_fn=target_train_set.collate_unlabeled,  # 只拼 x
            shuffle=True,
        )

        # 目标域有标签测试：直接用 test split，保持原 collate（含 x 和 y）
        target_test_set = CustomDataset(self.datasets_dir, mode='test')
        self.target_test_loader = DataLoader(
            target_test_set,
            batch_size=self.params.batch_size,
            collate_fn=target_test_set.collate,
            shuffle=False,
        )

        return self.target_train_loader, self.target_test_loader

class SaveBestStateDict(pl.Callback):
    def __init__(self, dirpath, monitor="val_f1", mode="max",
                 filename_tpl="epoch{epoch}_acc_{acc:.5f}_kappa_{kappa:.5f}_f1_{f1:.5f}.pth"):
        super().__init__()
        self.dirpath = dirpath
        self.monitor = monitor
        self.mode = mode
        self.filename_tpl = filename_tpl
        self.best = -math.inf if mode == "max" else math.inf
        os.makedirs(self.dirpath, exist_ok=True)

    def _to_float(self, x, default=None):
        if x is None:
            return default
        if isinstance(x, (int, float)):
            return float(x)
        if torch.is_tensor(x):
            return float(x.detach().cpu().item())
        return float(x)

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        # 只在主进程保存，避免 DDP 冲突
        if not trainer.is_global_zero:
            return

        mets = trainer.callback_metrics  # 包含本 epoch 你 log 的所有指标
        current = self._to_float(mets.get(self.monitor))
        if current is None:
            return

        improved = (current > self.best) if self.mode == "max" else (current < self.best)
        if not improved:
            return

        # 刷新最优值
        self.best = current

        # 你想写进文件名的指标（可按需增删/改名）
        acc   = self._to_float(mets.get("val_acc"),   default=float("nan"))
        kappa = self._to_float(mets.get("val_cohen"), default=float("nan"))
        f1    = self._to_float(mets.get("val_f1"),    default=float("nan"))
        epoch = int(trainer.current_epoch)

        filename = self.filename_tpl.format(epoch=epoch, acc=acc, kappa=kappa, f1=f1)
        model_path = os.path.join(self.dirpath, filename)

        # 只保存 backbone/你的 nn.Module 权重
        torch.save(pl_module.model.state_dict(), model_path)
        print("model save in " + model_path)