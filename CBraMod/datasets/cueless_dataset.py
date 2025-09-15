from torch.utils.data import Dataset, DataLoader
import numpy as np
from ..utils.util import to_tensor
import os
import pandas as pd
from typing import List
from scipy import signal

"""
all_subject_ids = range(1, 12)
session_ids = range(1, 6)
"""
class CustomDataset(Dataset):
    def __init__(self):
        super(CustomDataset, self).__init__()

    def collate(self, batch):
        x_data = np.array([x[0] for x in batch])
        y_label = np.array([x[1] for x in batch])
        return to_tensor(x_data), to_tensor(y_label).long()

class WordPredDatasetBySubj(CustomDataset):
    def __init__(self, data_dir, subj_ids: List[int]):
        super(WordPredDatasetBySubj, self).__init__()
        self.eeg_data = np.load(os.path.join(data_dir, 'all_eeg.npy'))
        self.metadata = pd.read_csv(os.path.join(data_dir, 'all_metadata.csv'))

        self.subj_ids = subj_ids
        self.indices = self.metadata[self.metadata['subject_id'].isin(self.subj_ids)].index.values
        
        self.eeg_data = self.eeg_data[self.indices]
        self.labels_word = self.metadata.loc[self.indices, 'words'].values
        self.labels_word = self.labels_word - 1 # 0-based for prediction
        
        print(len(self.indices), self.indices[:10], self.labels_word[:10])
        # Resample eeg_data from 500 to 400 along the last dimension
        self.eeg_data = signal.resample(self.eeg_data, 400, axis=-1)
        self.eeg_data = self.eeg_data.reshape(self.eeg_data.shape[0], self.eeg_data.shape[1], 2, 200)

        print(self.eeg_data.shape)
    
    def __len__(self):
        return len(self.eeg_data)
    
    def __getitem__(self, idx):
        return self.eeg_data[idx], self.labels_word[idx]
    

class WordPredDatasetBySess(CustomDataset):
    def __init__(self, data_dir, sess_ids: List[int]):
        super(WordPredDatasetBySess, self).__init__()
        self.eeg_data = np.load(os.path.join(data_dir, 'all_eeg.npy'))
        self.metadata = pd.read_csv(os.path.join(data_dir, 'all_metadata.csv'))
        
        self.sess_ids = sess_ids
        self.indices = self.metadata[self.metadata['session_id'].isin(self.sess_ids)].index.values
        
        self.eeg_data = self.eeg_data[self.indices]
        self.labels_word = self.metadata.loc[self.indices, 'words'].values
        self.labels_word = self.labels_word - 1 # 0-based for prediction

        self.eeg_data = signal.resample(self.eeg_data, 400, axis=-1)
        self.eeg_data = self.eeg_data.reshape(self.eeg_data.shape[0], self.eeg_data.shape[1], 2, 200)

        print(len(self.indices), self.indices[:10], self.labels_word[:10])

    
    def __len__(self):
        return len(self.eeg_data)
    
    def __getitem__(self, idx):
        return self.eeg_data[idx], self.labels_word[idx]

class SubjPredDatasetBySess(CustomDataset):
    def __init__(self, data_dir, sess_ids: List[int]):
        super(SubjPredDatasetBySess, self).__init__()
        self.eeg_data = np.load(os.path.join(data_dir, 'all_eeg.npy'))
        self.metadata = pd.read_csv(os.path.join(data_dir, 'all_metadata.csv'))
        
        self.sess_ids = sess_ids
        self.indices = self.metadata[self.metadata['session_id'].isin(self.sess_ids)].index.values

        self.eeg_data = self.eeg_data[self.indices]
        self.labels_subj = self.metadata.loc[self.indices, 'subject_id'].values
        self.labels_subj = self.labels_subj - 1 # 0-based for prediction

        self.eeg_data = signal.resample(self.eeg_data, 400, axis=-1)
        self.eeg_data = self.eeg_data.reshape(self.eeg_data.shape[0], self.eeg_data.shape[1], 2, 200)

        print(len(self.indices), self.indices[:10], self.labels_subj[:10])
    
    def __len__(self):
        return len(self.eeg_data)
    
    def __getitem__(self, idx):
        return self.eeg_data[idx], self.labels_subj[idx]

class LoadDataset(object):
    def __init__(self, params):
        self.params = params
        self.datasets_dir = params.datasets_dir
    
    def get_word_pred_loader_by_subj(self, config = None):
        if config is None:
            config = {
                "train": range(1, 10),
                "val": range(10, 11),
                "test": range(11, 12)
            }
        
        train_set = WordPredDatasetBySubj(self.datasets_dir, config['train'])
        val_set = WordPredDatasetBySubj(self.datasets_dir, config['val'])
        test_set = WordPredDatasetBySubj(self.datasets_dir, config['test'])
        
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

    def get_word_pred_loader_by_sess(self, config = None):
        if config is None:
            config = {
                'train': list(range(1, 4)),
                'val': list(range(4, 5)),
                'test': list(range(5, 6))
            }
        
        train_set = WordPredDatasetBySess(self.datasets_dir, config['train'])
        val_set = WordPredDatasetBySess(self.datasets_dir, config['val'])
        test_set = WordPredDatasetBySess(self.datasets_dir, config['test'])
        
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
    
    def get_subj_pred_loader_by_sess(self, config = None):
        if config is None:
            config = {
                'train': list(range(1, 4)),
                'val': list(range(4, 5)),
                'test': list(range(5, 6))
            }
        train_set = SubjPredDatasetBySess(self.datasets_dir, config['train'])
        val_set = SubjPredDatasetBySess(self.datasets_dir, config['val'])
        test_set = SubjPredDatasetBySess(self.datasets_dir, config['test'])
        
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
    
    def get_data_loader(self, split_by : str = 'default', task : str = 'word_pred', config = None):
        if task == 'word_pred':
            if split_by == 'subject':
                return self.get_word_pred_loader_by_subj(config)
            elif split_by == 'session':
                return self.get_word_pred_loader_by_sess(config)
        elif task == 'subj_pred':
            if split_by == 'session':
                return self.get_subj_pred_loader_by_sess(config)
        else:
            raise NotImplementedError(f"Task {task} split by {split_by} not supported,"
                        " the supported tasks are word_pred and subj_pred,"
                        " the supported splits are subject and session")


if __name__ == "__main__":
    dataset_dir = "/work/projects/project02629/datasets/processed/cueless/cueless_EEG_subject_identification/Dataset/derivatives/preprocessed_eeg"
    params = {
        "datasets_dir": dataset_dir,
        "batch_size": 128,
    }
    from types import SimpleNamespace
    params = SimpleNamespace(**params)
    load_dataset = LoadDataset(params)
    load_dataset.get_data_loader(split_by='subject', task='word_pred')
    load_dataset.get_data_loader(split_by='session', task='word_pred')
    load_dataset.get_data_loader(split_by='session', task='subj_pred')