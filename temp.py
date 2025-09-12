import os
import sys
import yaml
import torch
import argparse
import h5py

# sys.path.append(os.path.join(os.path.dirname(__file__), 'CBraMod'))
# sys.path.append(os.path.join(os.path.dirname(__file__), 'tent'))
# sys.path.append(os.path.join(os.path.dirname(__file__), 'the-brains-bitter-lesson'))

# # from the-brains-bitter-lesson
# from data.dataset import ProbingDataset, PaddingCollator
# import constants 


# argparser = argparse.ArgumentParser()
# argparser.add_argument("--dataset_name", type=str, default="gwilliams2022")
# # using the old ones
# argparser.add_argument("--preproc_root", type=str, default="/home/ydeng/datasets/processed/gwilliams")
# argparser.add_argument("--dataset_config", type=str, default="the-brains-bitter-lesson/datasets.yaml")
# argparser.add_argument("--training_config", type=str, default="the-brains-bitter-lesson/config.yaml")
# argparser.add_argument("--task", type=str, default="speech", choices=["speech", "voicing"])

# args = argparser.parse_args()

# datasets_config = yaml.safe_load(open(args.dataset_config, "r"))
# training_config = yaml.safe_load(open(args.training_config, "r"))

# datasets_config[args.dataset_name]["preproc_root"] = args.preproc_root

# train_set = ProbingDataset(args.dataset_name, datasets_config, "train", args.task)
# val_set = ProbingDataset(args.dataset_name, datasets_config, "val", args.task)
# test_set = ProbingDataset(args.dataset_name, datasets_config, "test", args.task)

# collator = PaddingCollator(
#     max_pad=constants.MAX_PAD,
# )

# train_loader = torch.utils.data.DataLoader(
#     train_set,
#     batch_size=training_config["batch_size"],
#     shuffle=True,
#     num_workers=training_config["num_workers"],
#     pin_memory=True,
#     collate_fn=collator
# )

# val_loader = torch.utils.data.DataLoader(
#     val_set,
#     batch_size=training_config["batch_size"],
#     shuffle=False,
#     num_workers=training_config["num_workers"],
#     pin_memory=True,
#     collate_fn=collator
# )

# test_loader = torch.utils.data.DataLoader(
#     test_set,
#     batch_size=training_config["batch_size"],
#     shuffle=False,
#     num_workers=training_config["num_workers"],
#     pin_memory=True,
#     collate_fn=collator
# )

# print(len(train_loader), len(val_loader), len(test_loader))

path = "/home/ydeng/datasets/processed/Gwilliams/test/sub-06_ses-0_task-1_preproc.h5"
preprocessed_recordings = h5py.File(path, "r")["data"]