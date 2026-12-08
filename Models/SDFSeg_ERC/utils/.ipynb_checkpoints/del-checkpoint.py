import os
import numpy as np
import random

import torch
from torch.utils.data import Dataset, DataLoader
import torchio as tio
import torch.nn.functional as F

device = 'cuda' if torch.cuda.is_available() else 'cpu'

losses_used = "/exp_correct_TL_Stage-1-equations_ERC-Manuals-Label-1-2-DICE"
task_path = "/datasets/work/hb-siesta/work/adi010/Task_FreeSurfer_1-5T_longit"
dataset_path = "/datasets/work/hb-siesta/work/adi010/ERC_dataset/ERC-NIFTI"
task_name_exp = "exp_correct_TL_Stage-1-equations_ERC-Manuals-Label-1-2-DICE"
print("-------", task_name_exp, "--- in dataset.py----")
max_tp = 2

import pandas as pd
import fnmatch
import re









