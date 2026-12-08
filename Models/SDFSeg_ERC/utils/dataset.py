import os
import numpy as np
import random

import torch
from torch.utils.data import Dataset, DataLoader
import torchio as tio
import torch.nn.functional as F

device = 'cuda' if torch.cuda.is_available() else 'cpu'

losses_used = "/exp_correct_TL_Stage-1-equations_ERC-Manuals-Label-1-2-DICE-SDF"
task_path = "/datasets/work/hb-siesta/work/adi010/Task_FreeSurfer_1-5T_longit"
dataset_path = "/datasets/work/hb-siesta/work/adi010/ERC_dataset/ERC-NIFTI"
task_name_exp = "exp_correct_TL_Stage-1-equations_ERC-Manuals-Label-1-2-DICE-SDF"
print("-------", task_name_exp, "--- in dataset.py----")
max_tp = 2

import pandas as pd
import fnmatch
import re



total_classes = 3


vol_crop_shape = (128, 64, 128)  
print("CROP SIZE:", vol_crop_shape)

def pkload(fname):
    with open(fname, 'rb') as f:
        return pickle.load(f)

class Pad(object):
    def __call__(self, sample):
        image = sample['image']
        label = sample['label']

        #image = np.pad(image, ((0, 0), (0, 0), (0, 5), (0, 0)), mode='constant')
        #label = np.pad(label, ((0, 0), (0, 0), (0, 5)), mode='constant')
        
        return {'image': image, 'label': label}
    #(240,240,155)>(240,240,160)


class ToTensor(object):
    """Convert ndarrays in sample to Tensors."""
    def __call__(self, sample):
        
        image = sample['image']
        label = sample['label']
        #print("beginning - label shape in tensor function", label.shape)
        total = image.shape[0]

        extra_shape = (1, 1) + vol_crop_shape
        #print(extra_shape)
        
        ## Making sure that all the numpy are same dimension of 12 time points
        #print("image shape before tensor", image.shape)
        for time in range(total, max_tp, 1):
            extra = np.full(extra_shape, 0)
            image = np.vstack([image, extra])
            label = np.vstack([label, extra])
            #print("image shape after stacking", image.shape)
        
        image = np.ascontiguousarray(image)
        image = torch.from_numpy(image).float()

        #print("after stacking - label shape in tensor function", label.shape)
        label = torch.from_numpy(label).long()
        label = label.squeeze(1) 
        label = F.one_hot(label, num_classes=3)
        ###label = F.one_hot(label, num_classes=2) # now it is only label 0 and 1
        #print("after one hot encoding - label shape in tensor function", label.shape)
        label = label.permute(0, 4, 1, 2, 3).contiguous()
        #label = label.squeeze() ## need to uncomment this for longitudinal dataset
        
        return {'image': image, 'label': label}


class more_Augmentations(object):

    def __call__(self, sample):

        image = sample['image']
        label = sample['label']
        #print("during augmentation", image.shape[0])

        if(random.uniform(0, 1)>0.5):
            #print("adding random noise..")
            rand_val =  random.uniform(0.1, 1)
            transform = tio.RandomNoise(mean=0, std=rand_val)
            for x in range(0, image.shape[0],1):
                image[x, :, :, :, :] = transform(image[x, :, :, :, :])
        
        if(random.uniform(0, 1)>0.5):
            #print("adding random gamma..")
            transform = tio.RandomGamma(log_gamma=(-0.3, 0.3))
            for x in range(0, image.shape[0],1):
                image[x, :, :, :, :] = transform(image[x, :, :, :, :])

        return {'image': image, 'label': label}

def cropping_function(volume):
    
    crop_size = vol_crop_shape
    image = volume
    
    #print("image shape in cropping_function beginning", image.shape)
    _, depth, height, width = image.shape
    
    # Calculate the starting indices for cropping
    start_depth = (depth - crop_size[0]) // 2
    start_height = (height - crop_size[1]) // 2
    start_width = (width - crop_size[2]) // 2

    # Calculate the ending indices for cropping
    end_depth = start_depth + crop_size[0]
    end_height = start_height + crop_size[1]
    end_width = start_width + crop_size[2]

    # Crop the volume
    image = image[:, start_depth:end_depth, start_height:end_height, start_width:end_width]

    return image

def transform(sample):
    trans = tio.Compose([
        more_Augmentations(),
        ToTensor()
    ])

    return trans(sample)


def transform_valid(sample):
    trans = tio.Compose([
        ToTensor()
    ])

    return trans(sample)

def string_to_tensor(s):
    # Convert string to list of ASCII values
    return torch.tensor([ord(c) for c in s], dtype=torch.int64)


def extract_timepoint(filename):
    """
    Sort by:
    1. Subject name
    2. Timepoint (bl=0, m06=6, m120=120, etc.)
    3. File type: regular < _ft < _seg
    """
    # Get base filename (remove path)
    fname = os.path.basename(filename).lower()

    # Extract subject name (everything before first "_")
    subject_match = re.match(r"([a-z0-9]+)", fname)
    subject_id = subject_match.group(1) if subject_match else ""

    # Extract timepoint
    if "bl" in fname:
        timepoint = 0
    else:
        match = re.search(r"m(\d{2,3})", fname)
        timepoint = int(match.group(1)) if match else float('inf')

    # Assign priority for file type: normal=0, _ft=1, _seg=2
    if "_seg" in fname:
        file_type = 2
    elif "_ft" in fname:
        file_type = 1
    else:
        file_type = 0

    return (subject_id, timepoint, file_type)


def extract_timepoint_only_seg(filename):
    """Extracts the month number from filenames. If 'bl' is present, returns 0."""
    if "bl" in filename.lower():
        return (0, "_seg" in filename)  # (time, is_seg)

    match = re.search(r"m(\d{2,3})", filename)
    timepoint = int(match.group(1)) if match else float('inf')
    
    return (timepoint, "_seg" in filename)  # Sort by time first, then _seg files last


class mydata_nnunet(Dataset):
    def __init__(self, pickle_root, mode='train', fold=0):

        self.pickle_root = pickle_root
        self.mode = mode
        self.fold = fold

        # Step 1: Load valid subject IDs from fold file
        file_path = os.path.join(pickle_root, f"fold_LH_RH/{self.mode}_fold_{self.fold}.txt")
        with open(file_path, 'r') as f:
            valid_ids = set(line.strip() for line in f if line.strip())
        
        # Step 2: Load permutation.csv
        df = pd.read_csv("/datasets/work/hb-siesta/work/adi010/Task_FreeSurfer_1-5T_longit/permutation_TP_LH_RH.csv")
        
        # Step 3: Filter to only include subjects in the current fold
        df_filtered = df[df['ID'].isin(valid_ids)].reset_index(drop=True)
        
        # Step 4: Store the filtered subject-timepoint pairs
        self.df = df_filtered
        self.data_entries = df_filtered[['ID', 'tp1', 'tp2']].values.tolist()

        ## EXTRAS
        #self.paths = [os.path.join(pickle_root) + file for file in os.listdir(pickle_root)]
        #file_path = pickle_root + self.mode + "_fold_" + str(self.fold) + ".txt"
        #image_path = pickle_root + 'npy_all_normalized-96-96-96-Step1-GT-FT-crop-reg-nnunet-style/'

    def __getitem__(self, index):
        subject_id, tp1, tp2 = self.data_entries[index]
        #print("GET ITEM")
        #print(subject_id, tp1, tp2)
    
        # Helper to build file paths
        def build_path(tp, filetype):
            # filetype can be 'image', 'label', 'feat'
            filename = f"{subject_id}_{tp}{filetype}.npy"
            #full_path = os.path.join(self.pickle_root, 'npy_all_normalized-96-96-96-Step1-GT-FT-crop-reg-nnunet-style', filename) 
            #full_path = os.path.join(self.pickle_root + '/npy_single_ERC_LONGIT_IMG-Stage-1', filename) 
            full_path = os.path.join(self.pickle_root + '/npy_label-1-2_ERC_LONGIT_IMG-and-GT-Manual-Stage-1', filename) 
            #print(full_path)
            return full_path

        if self.mode == 'train':
     
            # Load image
            image1 = cropping_function(np.load(build_path(tp1, '')))
            image2 = cropping_function(np.load(build_path(tp2, '')))
            image = np.stack([image1, image2], axis=0)
        
            # Load label
            label1 = cropping_function(np.load(build_path(tp1, '_seg')))
            label1[label1 == -1] = 0
            label2 = cropping_function(np.load(build_path(tp2, '_seg')))
            label2[label2 == -1] = 0
            label = np.stack([label1, label2], axis=0)
        
            # Load feature
            #feat1 = np.load(build_path(tp1, '_ft'))
            #feat2 = np.load(build_path(tp2, '_ft'))
            #feat = np.stack([feat1, feat2], axis=0)

            # Adding just_id with tps
            just_id = []
            subject_id_mod = subject_id.replace("_left", "")
            subject_id_mod = subject_id_mod.replace("_right", "")
            #print("After", subject_id_mod)
            just_id.append((subject_id_mod + '_' + tp1))
            just_id.append((subject_id_mod + '_' + tp2))
        
            image = np.array(image)
            label = np.array(label)
            #feat = np.array(feat)
            #just_id = np.array(subject_id)

            #print("TRAIN: Value of just_id", just_id)
            
            #print("TRAIN DIMENSION - IMAGE:", image.shape, "LABEL:", label.shape)
            #print("image shape after all the stacking", image.shape)
            sample = {'image': image, 'label': label}
            sample = transform(sample)

            #feat_tensor = torch.from_numpy(feat).float()
            
            #total_tp = int(len(path)/2)+1
            total_tp = 2
        
            #return sample['image'].to(device), sample['label'].to(device), total_tp, just_id, feat_tensor.to(device)
            return sample['image'].to(device), sample['label'].to(device), total_tp, just_id

            
            
        elif self.mode == 'valid' or self.mode == 'test':

            # Load image
            image1 = cropping_function(np.load(build_path(tp1, '')))
            image2 = cropping_function(np.load(build_path(tp2, '')))
            image = np.stack([image1, image2], axis=0)
        
            # Load label
            label1 = cropping_function(np.load(build_path(tp1, '_seg')))
            label1[label1 == -1] = 0
            label2 = cropping_function(np.load(build_path(tp2, '_seg')))
            label2[label2 == -1] = 0
            label = np.stack([label1, label2], axis=0)
        
            # Load feature
            #feat1 = np.load(build_path(tp1, '_ft'))
            #feat2 = np.load(build_path(tp2, '_ft'))
            #feat = np.stack([feat1, feat2], axis=0)

            # Adding just_id with tps
            just_id = []
            subject_id_mod = subject_id.replace("_left", "")
            subject_id_mod = subject_id_mod.replace("_right", "")
            #print("After", subject_id_mod)
            just_id.append((subject_id_mod + '_' + tp1))
            just_id.append((subject_id_mod + '_' + tp2))
        
            image = np.array(image)
            label = np.array(label)
            #feat = np.array(feat)
            #just_id = np.array(subject_id)
            #print("shape of just_id", just_id.shape)
            
            #print("before", image.shape, label.shape)
            #print("image shape after all the stacking", image.shape)
            sample = {'image': image, 'label': label}
            sample = transform_valid(sample)

            #feat_tensor = torch.from_numpy(feat).float()
            
            #total_tp = int(len(path)/2)+1
            total_tp = 2
        
            #return sample['image'].to(device), sample['label'].to(device), total_tp, just_id, feat_tensor.to(device)
            return sample['image'].to(device), sample['label'].to(device), total_tp, just_id
                        
            
    def __len__(self):
        return len(self.data_entries)

    #def collate(self, batch):
    #    return [torch.cat(v) for v in zip(*batch)]
    
    def collate(self, batch):
        images = torch.stack([item[0] for item in batch], dim=0)  # Shape: (batch_size, time_steps, channels, height, width, depth)
        labels = torch.stack([item[1] for item in batch], dim=0)  # Same shape as images
        total_tps = torch.tensor([item[2] for item in batch], dtype=torch.int)  # Convert list of integers to a tensor
        #ids = np.array([item[3] for item in batch])  # Keep IDs as a NumPy array
        ids = [item[3] for item in batch]  # Return as list
        #ft_all = torch.stack([item[4] for item in batch], dim=0)  # Different shape from images
        
        return images, labels, total_tps, ids
        #return images, labels, total_tps, ids, ft_all







