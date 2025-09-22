from torch.utils.data import Dataset, DataLoader
import numpy as np
from utils.util import to_tensor
import os
import pandas as pd
from typing import List
from scipy import signal
from datasets.config import SplitConfig
import yaml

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
        return to_tensor(x_data)/10, to_tensor(y_label).long()

class CustomDatasetWithSplit(CustomDataset):
    def __init__(self, eeg_data, metadata, split_indices, task):
        super(CustomDatasetWithSplit, self).__init__()
        self.indices = split_indices
        self.eeg_data = eeg_data[self.indices]
        self.eeg_data = signal.resample(self.eeg_data, 400, axis=-1)
        self.eeg_data = self.eeg_data.reshape(self.eeg_data.shape[0], self.eeg_data.shape[1], 2, 200)

        if task == 'word_pred':
            self.labels = metadata.loc[self.indices, 'words'].values
            self.labels = self.labels - 1 # 0-based for prediction
        elif task == 'subj_pred':
            self.labels = metadata.loc[self.indices, 'subject_id'].values
            self.labels = self.labels - 1 # 0-based for prediction
        else:
            raise NotImplementedError(f"Task {task} not supported")
    
    def __len__(self):
        return len(self.eeg_data)
    
    def __getitem__(self, idx):
        return self.eeg_data[idx], self.labels[idx]

class LoadDataset(object):
    def __init__(self, params):
        self.params = params
        self.datasets_dir = params.datasets_dir

    def get_data_loader(self, config: SplitConfig):
        self.eeg_data = np.load(os.path.join(self.datasets_dir, 'all_eeg.npy'))
        self.metadata = pd.read_csv(os.path.join(self.datasets_dir, 'all_metadata.csv'))

        # Add a new column in metadata, e.g., 'new_col' initialized to 0
        self.metadata['set'] = 'invalid' 
        # Assign a trial id for each row, indicating its rank within (subject_id, session_id) group
        group = self.metadata.groupby(['subject_id', 'session_id'])
        self.metadata['trial_id'] = group.cumcount()
        self.metadata['trial_cnt'] = group.transform('size')
        
        # set the trial id for each subject/session, which is the index of the trial of this subject in this session

        for sample in self.metadata.itertuples():
            trial_range = (0, sample.trial_cnt - 1)
            if config.is_test(sample.session_id, sample.subject_id, sample.trial_id, trial_range=trial_range):
                self.metadata.loc[sample.Index, 'set'] = 'test'
            elif config.is_val(sample.session_id, sample.subject_id, sample.trial_id, trial_range=trial_range):
                self.metadata.loc[sample.Index, 'set'] = 'val'
            else:
                self.metadata.loc[sample.Index, 'set'] = 'train'

        train_indices = self.metadata[self.metadata['set'] == 'train'].index.values
        val_indices = self.metadata[self.metadata['set'] == 'val'].index.values
        test_indices = self.metadata[self.metadata['set'] == 'test'].index.values


        print(len(train_indices), len(val_indices), len(test_indices))

        test_set = CustomDatasetWithSplit(self.eeg_data, self.metadata, test_indices, config.task)
        val_set = CustomDatasetWithSplit(self.eeg_data, self.metadata, val_indices, config.task)
        train_set = CustomDatasetWithSplit(self.eeg_data, self.metadata, train_indices, config.task)

        # print(len(train_set), len(val_set), len(test_set))
        # print(len(train_set) + len(val_set) + len(test_set))

        print(len(test_set), self.metadata.loc[test_set.indices[:10]].values, test_set.indices[:10], test_set.labels[:10])
        print(len(val_set), self.metadata.loc[val_set.indices[:10]].values, val_set.indices[:10], val_set.labels[:10])
        print(len(train_set), self.metadata.loc[train_set.indices[:10]].values, train_set.indices[:10], train_set.labels[:10])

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
    
        

if __name__ == "__main__":
    dataset_dir = "/work/projects/project02629/datasets/processed/cueless/cueless_EEG_subject_identification/Dataset/derivatives/preprocessed_eeg"
    config_file = "/work/projects/project02629/yangshen/B2T-TTT/configs/cueless_dataset_test_subj_val_trial.yaml"
    params = {
        "datasets_dir": dataset_dir,
        "batch_size": 128,
    }
    from types import SimpleNamespace
    params = SimpleNamespace(**params)
    load_dataset = LoadDataset(params)
    # load_dataset.get_data_loader_legacy(split_by='subject', task='word_pred')
    # load_dataset.get_data_loader_legacy(split_by='session', task='word_pred')
    # load_dataset.get_data_loader_legacy(split_by='session', task='subj_pred')

    config = yaml.safe_load(open(config_file, "r"))
    config = SplitConfig(**config)

    load_dataset.get_data_loader(config)