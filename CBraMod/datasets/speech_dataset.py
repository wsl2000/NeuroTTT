from torch.utils.data import Dataset, DataLoader
import numpy as np
from utils.util import to_tensor

import lmdb
import pickle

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
        label = pair['label']
        # print(key)
        # print(data.shape)
        # print(label)
        return data/100, label

    def collate(self, batch):
        x_data = np.array([x[0] for x in batch])
        y_label = np.array([x[1] for x in batch])
        return to_tensor(x_data), to_tensor(y_label).long()

# 把有标签数据集包装成“无标签视图”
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

class LoadDataset(object):
    def __init__(self, params):
        self.params = params
        self.datasets_dir = params.datasets_dir

    def get_data_loader(self):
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


    def get_target_loaders(self):
        # 目标域无标签训练：基于 train split，但抹掉标签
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
