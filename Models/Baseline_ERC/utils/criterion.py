import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import pickle
import datetime
import matplotlib.pyplot as plt
import pandas as pd

from utils.helpers import *

device = 'cuda' if torch.cuda.is_available() else 'cpu'

losses_used = "/step-1-manual-gt-ERC-label-1-and-2"
task_path = "/datasets/work/hb-siesta/work/adi010/Task_FreeSurfer_1-5T_cross"
task_name_exp = "step-1-manual-gt-ERC-label-1-and-2"
dataset_path = "/datasets/work/hb-siesta/work/adi010/FreeSurfer_Dataset/Longit_nnUNet_folders/LongiSeg_raw/Dataset800_ERCManuals"
print("-------", task_name_exp, "--- in criterion.py----")

file_loc = task_path + "/Demographics-ADNI-1-5T-MNI-ICV.csv"
demographics = pd.read_csv(file_loc)[['ID', 'TP', 'Age', 'Diagnosis', 'ICV']] 
max_tp = 1

# Define the mapping of strings to numbers
mapping = {
    "Healthy control": 1,
    "MCI patient": 2,
    "AD patient": 3,
    "Fronto-temporal Dementia": -1,
    "Primary Progressive Aphasia": -1,
    "Other": -1
}

#epsilon = torch.tensor(1e-8, dtype=torch.float32)
epsilon = torch.tensor(0.0, dtype=torch.float32, requires_grad=True)

#Equation for AD patient in Hippocampus_Adj:  + x^1 + x^2

def clear_gpu_memory():
    torch.cuda.empty_cache()

def healthy_control(x):
    return -1.088e+00 + 2.579e-01 * x - 1.587e-02 * x**2

def mci_patient(x):
    return -1.506e+00 +  3.381e-01 * x - 1.949e-02 * x**2

def ad_patient(x):
    return -7.694e-01 + 2.965e-02 * x + 8.428e-03 * x**2

def plotting_vol_loss(hippocampus_adj_change, hippocampus_adj_mean, diagnosis_np, cur_fold):

    #print("fold while plotting data points curve :", cur_fold)
    # Convert to NumPy array
    #diagnosis_np = diagnosis.numpy()
    
    #print("hippocampus_adj_change type:", type(hippocampus_adj_change))
    #print("hippocampus_adj_mean type:", type(hippocampus_adj_mean))
    #print("diagnosis type:", type(diagnosis_np))
    #print("diagnosis vals:", diagnosis)

    # Define the range of x values
    x_values = np.linspace(1, 10, 400)  # Adjust the range as needed
    
    # Evaluate the polynomials for each x value
    y_healthy = healthy_control(x_values)
    y_mci = mci_patient(x_values)
    y_ad = ad_patient(x_values)
    
    # Flatten the arrays
    hippocampus_adj_change_flat = hippocampus_adj_change.flatten()
    hippocampus_adj_mean_flat = hippocampus_adj_mean.flatten()
    diagnosis_flat = diagnosis_np.flatten()
    
    # Set up color map for diagnosis values
    colors = {-1: 'black', 1: 'green', 2: 'orange', 3: 'red'}
    
    # Create a list of colors based on diagnosis values, ignoring -1
    point_colors = [colors[val] for val in diagnosis_flat]
    
    # Plot the results
    plt.figure(figsize=(10, 6))
    plt.plot(x_values, y_healthy, label="Healthy Control", color="green", linewidth=2)
    plt.plot(x_values, y_mci, label="MCI Patient", color="orange", linewidth=2)
    plt.plot(x_values, y_ad, label="AD Patient", color="red", linewidth=2)
    
    # Add scatter plot for hippocampus_adj_change and hippocampus_adj_mean
    plt.scatter(hippocampus_adj_mean_flat, hippocampus_adj_change_flat, color=point_colors, label="Data Points", alpha=0.3)
    
    # Customize the plot
    plt.xlabel("Mean Volume (Hippocampus_Adj)")
    plt.ylabel("Volume Change per Year (Hippocampus_Adj)")
    plt.title("Polynomial Fits and Data Points")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    
    current_time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    plt.savefig(task_path + losses_used + '/vol_loss_plots/' + f"fold_{cur_fold}_plot_{current_time}.png")
    
    #plt.show()
    plt.close() 

    return

def vol_loss_calculate(get_volume, total_tp, ages, ICVs, diagnosis, cur_fold):
    # Load the model parameters from the file
    with open('/datasets/work/hb-siesta/work/adi010/Task_ADNI_1-5T_longit/model_params.pkl', 'rb') as f:
        params, mean_val = pickle.load(f)
    
    loss = []

    all_hippocampus_adj_change = []
    all_hippocampus_mean = []
    all_diagnosis = []

    
    for b in range(total_tp.shape[0]):  # Iterate over batches
        cur_total_tp = total_tp[b]
        
        if cur_total_tp <= 1:  # Skip batches with insufficient time points
            continue
        
        # Precompute hippocampus and adjusted hippocampus in-place
        hippocampus = get_volume[b, :cur_total_tp, 1] + get_volume[b, :cur_total_tp, 2]
        hippocampus_adj = (hippocampus - (params['Intercept'] + params['ICV'] * ICVs[b, :cur_total_tp]) + mean_val) / 1000
        
        # Compute mean and differences for volumes and ages
        hippocampus_mean = (hippocampus_adj[:-1] + hippocampus_adj[1:]) / 2
        age_diff = np.diff(ages[b, :cur_total_tp])
        vol_diff = np.diff(hippocampus) / 100
        
        # Compute volume changes per unit age
        hippocampus_adj_change = -1* (vol_diff / age_diff)  # Add epsilon to prevent division by zero

        # Store values for plotting
        all_hippocampus_adj_change.append(hippocampus_adj_change)
        all_hippocampus_mean.append(hippocampus_mean)
        all_diagnosis.append(diagnosis[b, :-1])  # Exclude last TP since `diff` reduces length


        # Compute loss for this batch
        cur_loss = []
        for i in range(cur_total_tp - 1):  # Process valid time points
            if diagnosis[b][i] == 1:
                distances = np.abs(hippocampus_adj_change[i] - healthy_control(hippocampus_mean[i]))
            elif diagnosis[b][i] == 2:
                distances = np.abs(hippocampus_adj_change[i] - mci_patient(hippocampus_mean[i]))
            elif diagnosis[b][i] == 3:
                distances = np.abs(hippocampus_adj_change[i] - ad_patient(hippocampus_mean[i]))
            else:
                continue  # Skip invalid diagnosis
            cur_loss.append(distances)
        
        if cur_loss:
            loss.append(np.mean(cur_loss))  # Store mean loss for the batch

        #print("hippocampus_adj_change\n", hippocampus_adj_change, "\n------\n")
        #print("hippocampus_adj_mean\n", hippocampus_mean, "\n------\n")
        
        # Explicitly clear large arrays
        del hippocampus, hippocampus_adj, hippocampus_mean, age_diff, vol_diff, hippocampus_adj_change
        clear_gpu_memory()
    
    # Final loss calculation
    if not loss:  # Check if loss list is empty
        print("No valid loss values calculated.")
        final_loss = torch.tensor(0.0, requires_grad=True) + epsilon
    else:
        loss_tensor = torch.tensor(loss, dtype=torch.float32)
        final_loss = loss_tensor.mean()
        final_loss += torch.tensor(0.0, requires_grad=True)
    
    print("Final Vol Loss:", final_loss)
    # Call plotting function
    plotting_vol_loss(np.array(all_hippocampus_adj_change), np.array(all_hippocampus_mean), np.array(all_diagnosis), cur_fold)

    return final_loss

def vol_loss_calculate_old(get_volume, total_tp, ages, ICVs, diagnosis, cur_fold):

    print("############## IN OLD FUNCTION")
    #print(get_volume.shape)
    #print(get_volume)
    #print("total tp", type(total_tp))
    #print(ages)
    #print("type icv", type(ICVs))
    #print("type diagnosis", type(diagnosis))
    #print('\n\n')

    # Load the model parameters from the file
    with open('/datasets/work/hb-siesta/work/adi010/Task_ADNI_1-5T_longit/model_params.pkl', 'rb') as f:
        params, mean_val = pickle.load(f)
    
    loss = []
    hippocampus = get_volume[:, :, 1]+get_volume[:, :, 2]
    #print("hippocampus shape:",hippocampus.shape)
    #print("hippocampus \n",hippocampus,"\n\n")

    hippocampus_adj = np.zeros_like(hippocampus)
    hippocampus_mean = np.zeros_like(hippocampus)
    vol_diff = np.zeros_like(hippocampus)
    age_diff = np.zeros_like(ages)
    
    #print("hippocampus adj shape \n",hippocampus_adj.shape,"\n\n")
    
    for b in range(0, total_tp.shape[0], 1):
        
        cur_total_tp = total_tp[b] 
        #print("current total_tp", cur_total_tp)
        
        #print(get_volume[b])
        #print(ages[b])
        #print(ICVs[b])
        #print(diagnosis[b])

        #print("index in adj calculation")
        for i in range(0, cur_total_tp, 1):
            #print(b, i)
            #if math.isnan(ages[b][i]):
            #    ages[b][i] = (ages[b][i-1] + ages[b][i+1])/2
            #    print("ages in i is nan", ages[b][i])
            #print("time point", i, "val", get_volume[b][i][1]+get_volume[b][i][2], "age", ages[b][i], "ICV", ICVs[b][i], "diagnosis", diagnosis[b][i])
            #print("params['Intercept'] and params['ICV']", params['Intercept'], params['ICV'])
            predicted_volume = params['Intercept'] + params['ICV'] * ICVs[b][i]
            hippocampus_adj[b][i] = (hippocampus[b][i] - predicted_volume + mean_val) / 1000

        #print("index in mean calculation")
        for i in range(0, cur_total_tp-1, 1):
            #hippocampus_mean = (hippocampus_adj + np.roll(hippocampus_adj, shift=-1, axis=1)) / 2
            #print(b, i, hippocampus_adj[b][i], hippocampus_adj[b][i+1])
            hippocampus_mean[b][i] = (hippocampus_adj[b][i] + hippocampus_adj[b][i+1]) / 2
            age_diff[b][i] = ages[b][i+1] - ages[b][i]
            vol_diff[b][i] = (hippocampus[b][i] - hippocampus[b][i+1])/100

     
        # Remove the last element along axis=2
        #hippocampus_mean = hippocampus_mean[:, :-1]
        
        #print("hippocampus_adj\n", hippocampus_adj, "\n------\n")
        #print("hippocampus_mean\n", hippocampus_mean, "\n------\n")
        #print("ages\n", ages, "\n------\n")
        #print("age_diff\n", age_diff, "\n------\n")
        #print("vol_diff\n", vol_diff, "\n------\n")
        
    hippocampus_adj_change = vol_diff/age_diff
    plotting_vol_loss(hippocampus_adj_change, hippocampus_mean, diagnosis, cur_fold)
    
    del hippocampus, vol_diff, age_diff
    clear_gpu_memory()

    """
    print("hippocampus_adj_change\n", hippocampus_adj_change, "\n------\n")
    print("hippocampus_adj_mean\n", hippocampus_mean, "\n------\n")
    print("diagnosis\n", diagnosis, "\n------\n")

    print("hippocampus_adj_change\n", hippocampus_adj_change.shape, "\n------\n")
    print("hippocampus_adj_mean\n", hippocampus_mean.shape, "\n------\n")
    print("diagnosis\n", diagnosis.shape, "\n------\n")
    """
    batch_loss = []
    for b in range(0, total_tp.shape[0], 1):
        #print("\n\nBATCH:", b)
        cur_loss = []
        distances = 0
        cur_total_tp = total_tp[b] 
        #print("\nTotal time point", cur_total_tp)
        for i in range(0, cur_total_tp-1, 1): # becuase in calucation we do shift and get 1 less value
            #print(b, i)
            #print("hippocampus_adj_change", hippocampus_adj_change[b][i], "hippocampus_adj_mean", hippocampus_adj_mean[b][i], "diagnosis", diagnosis[b][i])
            if(diagnosis[b][i] == 1):
                distances = np.abs(hippocampus_adj_change[b][i] - healthy_control(hippocampus_mean[b][i]))
            elif(diagnosis[b][i] == 2):
                distances = np.abs(hippocampus_adj_change[b][i] - mci_patient(hippocampus_mean[b][i]))
            elif(diagnosis[b][i] == 3):
                distances = np.abs(hippocampus_adj_change[b][i] - ad_patient(hippocampus_mean[b][i]))
            #print(distances)
            cur_loss.append(distances)
            #print("loss append:", cur_loss)
    
        batch_loss.append(np.mean(cur_loss))
        
        #print(batch_loss)
        #print(batch_loss_tensor)
        #print("\n")    

        del cur_loss, distances
        clear_gpu_memory()

    if np.isnan(batch_loss).any():
        print("batch_loss contains NaN values")
        loss = torch.tensor(0.0, requires_grad=True) + epsilon
    else:    
        batch_loss_tensor = torch.tensor(batch_loss, dtype=torch.float32)
        loss = batch_loss_tensor.mean()
        loss = loss + torch.tensor(0.0, requires_grad=True)
        del batch_loss_tensor
        clear_gpu_memory()

    print("Final Vol Loss in old", loss)
    return loss

    
def smoothness_updated(get_volume, total_tp, ages, roi_val):

    #print(get_volume)
    #print(total_tp)
    #print(ages)
    
    loss = []
    batch_temp = []
    for b in range(0, total_tp.shape[0], 1):
        
        cur_total_tp = total_tp[b] 
        #print("current total_tp", cur_total_tp)
        #print(get_volume[b])
        #print(ages[b])
        #print("i , j , k")

        whole_loss = []
        temp = []
        #print("Loop runs till 0 to ", cur_total_tp-2, "for time point of", total_tp[b] )
        for i in range(0, cur_total_tp-2, 1):
            #print(i)
            j = i+1
            k = i+2
            #print(i, j, k)
            if math.isnan(ages[b][i]):
                ages[b][i] = (ages[b][i-1] + ages[b][i+1])/2
                print("ages in i is nan", ages[b][i])
            if math.isnan(ages[b][j]):
                ages[b][j] = (ages[b][j-1] + ages[b][j+1])/2
                print("ages in j is nan", ages[b][j])
            if math.isnan(ages[b][k]):
                ages[b][k] = (ages[b][k-1] + ages[b][k+1])/2
                print("ages in k is nan", ages[b][k])
            #print("time point", i, "val", get_volume[b][i][roi_val], "age", ages[b][i])
            #print("time point", j, "val", get_volume[b][j][roi_val], "age", ages[b][j])
            #print("time point", k, "val", get_volume[b][k][roi_val], "age", ages[b][k])
            w_ij = torch.abs(ages[b][j] - ages[b][i])
            w_jk = torch.abs(ages[b][k] - ages[b][j])
            #print("w_ij", w_ij, "--- w_jk", w_jk)
            V_mean = ((w_ij * get_volume[b][i][roi_val]) + (w_jk * get_volume[b][k][roi_val])) / (w_ij + w_jk)
            #print(V_mean)
            #calc = nn.MSELoss(reduction='mean')
            #cur_loss = calc(get_volume[b][j] - V_mean)
            ### The expression torch.norm(a, p=2) ** 2 computes the squared Euclidean norm (or squared L2 norm) of the tensor a
            cur_loss = torch.norm(get_volume[b][j][roi_val] - V_mean, p=2) ** 2
            temp.append(cur_loss)
            whole_loss = torch.stack(temp)
            #print("######## whole losses", whole_loss)
            del V_mean
            #clear_gpu_memory()

        
        if (cur_total_tp>2):
            #print("mean of whole loss : ", torch.mean(whole_loss))
            batch_temp.append(torch.mean(whole_loss))
            loss = torch.stack(batch_temp)
        #print("for batch", b, "loss is:", loss)

    del whole_loss, temp, batch_temp
    clear_gpu_memory()

    if len(loss) == 0:
        loss = torch.tensor(0.0, requires_grad=True) + epsilon
    else:    
        loss = torch.mean(loss) + epsilon
        loss = loss + torch.tensor(0.0, requires_grad=True)
    return loss

def smoothness(get_volume, total_tp):

    loss = []
    batch_temp = []
    for b in range(0, total_tp.shape[0], 1):
        
        cur_total_tp = total_tp[b] 
        #print("current total_tp", cur_total_tp)
        #print(get_volume[b])
        #print("i , j , k")

        whole_loss = []
        temp = []
        for i in range(0, cur_total_tp-2, 1):
            j = i+1
            k = i+2
            #print(i, j, k)
            #print("time point", i, "val", get_volume[b][i])
            #print("time point", j, "val", get_volume[b][j])
            #print("time point", k, "val", get_volume[b][k])
            V_mean = (get_volume[b][i] + get_volume[b][k]) / 2
            #print(V_mean)
            #calc = nn.MSELoss(reduction='mean')
            #cur_loss = calc(get_volume[b][j] - V_mean)
            ### The expression torch.norm(a, p=2) ** 2 computes the squared Euclidean norm (or squared L2 norm) of the tensor a
            cur_loss = torch.norm(get_volume[b][j] - V_mean, p=2) ** 2
            temp.append(cur_loss)
            whole_loss = torch.stack(temp)
            #print("######## whole losses", whole_loss)
            del V_mean
            #clear_gpu_memory()

        
        if (cur_total_tp>2):
            #print("mean of whole loss : ", torch.mean(whole_loss))
            batch_temp.append(torch.mean(whole_loss))
            loss = torch.stack(batch_temp)
        #print("for batch", b, "loss is:", loss)

    del whole_loss, temp, batch_temp
    clear_gpu_memory()

    if len(loss) == 0:
        loss = torch.tensor(0.0, requires_grad=True) + epsilon
    else:    
        loss = torch.mean(loss) + epsilon
        loss = loss + torch.tensor(0.0, requires_grad=True)
    return loss

def quadratic_model(x, a, b, c):
    return a * x**2 + b * x + c

def age_constraint(get_volume, total_tp, ages):

    loss = []
    batch_vol_total_np = []
    batch_vol_total = []
    #print("############ in age constraint ############")
    #print("Volumes", get_volume)
    #print("time point", total_tp)
    #print("ages", ages)
    
    for b in range(0, total_tp.shape[0], 1):

        #print("batch :", b)
        cur_total_tp = total_tp[b] 
        one_vol_total = []
        temp_full_error = []
        for ll in range(0, cur_total_tp, 1):
            cur_age = ages[b, ll]
            if (not math.isnan(cur_age)):
                my_vol_LH = get_volume[b, ll, 1]
                my_vol_RH = get_volume[b, ll, 2]
                #print("Age", cur_age.item(), "Volume LH", my_vol_LH.item(), "Volume RH", my_vol_RH.item())
                actual_vol_LH = quadratic_model(x=cur_age, a=-0.18408087740848428, b=12.972866265659233, c=2737.2051019277146)
                actual_vol_RH = quadratic_model(x=cur_age, a=-0.4374767107074925, b=49.34600659317594, c=1546.8515880180278)
                #print("Age", cur_age.item(), "actual LH", actual_vol_LH.item(), "actual RH", actual_vol_RH.item())
                error_LH = np.abs(actual_vol_LH - my_vol_LH)
                error_RH = np.abs(actual_vol_RH - my_vol_RH)
                full_error = error_LH + error_RH 
                temp_full_error.append(full_error)
                one_vol_total = torch.stack(temp_full_error)
            else:
                print("---------------------- nan found !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")

        del temp_full_error, full_error
            
        #print("before mean", one_vol_total)
        one_vol_total = torch.mean(one_vol_total)
        #print("after mean", one_vol_total)

        batch_vol_total_np.append(one_vol_total)
        batch_vol_total = torch.stack(batch_vol_total_np)
        #print("batch :", b, "total loss", batch_vol_total)

    #print("loss 3 batches", batch_vol_total)
    del one_vol_total, batch_vol_total_np
    clear_gpu_memory()
    
    loss = torch.mean(batch_vol_total)
    #print("loss3 val -", loss)
    loss = loss/1000
    loss = loss + epsilon
    loss = loss + torch.tensor(0.0, requires_grad=True)
    
    return loss 


def TemporalDiceScore(preds):

    smooth=1e-5
    temporal_dice_score = 0.0
    #print("prediciton size", preds.shape)

    # Compute Dice score between consecutive time steps
    for t in range(1, preds.size(1)):  # Loop through time steps
        pred_prev = preds[:, t-1, :, :, :].view(preds.size(0), -1)  # Flatten the predictions for t-1
        pred_curr = preds[:, t, :, :, :].view(preds.size(0), -1)    # Flatten the predictions for t

        # Calculate the intersection and the sums of the current and previous predictions
        intersection = (pred_prev * pred_curr).sum(dim=-1)
        pred_sum = pred_prev.sum(dim=-1) + pred_curr.sum(dim=-1)

        # Calculate the Dice coefficient
        dice = (2.0 * intersection + smooth) / (pred_sum + smooth)
        temporal_dice_score += dice.mean()  

    # Return the average Dice score across all time step pairs
    return temporal_dice_score / (preds.size(1) - 1)


def TemporalDiceLossUnlabeled(preds):

    smooth = 1e-6
    dice_loss = 0.0
        
    # Iterate through time steps
    for t in range(1, preds.size(1)):  # Time dimension is usually 1
        pred_prev = preds[:, t-1, :, :, :].view(preds.size(0), -1)  # Flatten the previous time step
        pred_curr = preds[:, t, :, :, :].view(preds.size(0), -1)  # Flatten the current time step

        # Compute intersection and union between consecutive time steps
        intersection = (pred_prev * pred_curr).sum(dim=1)
        dice = (2. * intersection + smooth) / (pred_prev.sum(dim=1) + pred_curr.sum(dim=1) + smooth)

        # Add the dice loss (1 - dice coefficient)
        dice_loss += 1 - dice.mean()
    
    # Return the average dice loss across all time steps
    return dice_loss / (preds.size(1) - 1)


def TemporalDiceLossUnlabeledBatch(preds):
    
    smooth = 1e-6
    batch_dice_loss = 0.0

    # Iterate through the batch
    for b in range(preds.size(0)):  # Batch dimension is 0
        time_dice_loss = 0.0

        # Iterate through time steps
        for t in range(1, preds.size(1)):  # Time dimension is 1
            pred_prev = preds[b, t-1, :, :, :].view(-1)  # Flatten the previous time step
            pred_curr = preds[b, t, :, :, :].view(-1)  # Flatten the current time step

            # Compute intersection and union between consecutive time steps
            intersection = (pred_prev * pred_curr).sum()
            dice = (2. * intersection + smooth) / (pred_prev.sum() + pred_curr.sum() + smooth)

            # Add the dice loss (1 - dice coefficient) across time points
            time_dice_loss += 1 - dice

        # Take the average dice loss across time points for the current batch sample
        batch_dice_loss += time_dice_loss / (preds.size(1) - 1)

    # Return the average dice loss across batches
    return batch_dice_loss / preds.size(0)

def TemporalBCELoss(preds):
    
    # Rename bce_loss to bce_loss_function to avoid conflict
    #bce_loss_function = nn.BCEWithLogitsLoss(reduction='none')
    bce_loss_function = nn.BCEWithLogitsLoss()
    #bce_loss_function = nn.BCELoss(reduction='none')

    batch_size = preds.size(0)
    time_steps = preds.size(1)

    # Initialize a tensor to store the loss per subject (per batch element)
    loss_per_subject = torch.zeros(batch_size, device=preds.device)

    # Iterate over the batch (subjects)
    for b in range(batch_size):
        subject_loss = 0.0  # Accumulated loss for one subject

        # Iterate over time steps
        for t in range(1, time_steps):
            #pred_prev = preds[b, t-1]  # Predictions at previous time step
            #pred_curr = preds[b, t]    # Predictions at current time step
            pred_prev = preds[b, t-1].view(preds.size(0), -1)
            pred_curr = preds[b, t].view(preds.size(0), -1)

            # Compute BCE loss between consecutive time steps
            bce_loss_value = bce_loss_function(pred_curr, pred_prev).mean()  # Mean across spatial dimensions
            subject_loss += bce_loss_value  # Accumulate loss across time points

        # Average loss across time points for each subject
        loss_per_subject[b] = subject_loss / (time_steps - 1)

    # Average loss across all subjects in the batch
    return loss_per_subject.mean()
    

def TemporalHLFCLoss(features):
    
    smooth = 1e-6
    mse_loss = nn.MSELoss()  # Example: Mean Squared Error for feature consistency
    
    temporal_loss = 0.0
    num_time_steps = features.size(1)

    # Compute feature consistency between consecutive time points
    for t in range(1, num_time_steps):
        feat_prev = features[:, t-1, :, :, :, :]  # Feature maps at time step t-1
        feat_curr = features[:, t, :, :, :, :]      # Feature maps at time step t

        # Compute MSE loss between consecutive feature maps
        temporal_loss += mse_loss(feat_curr, feat_prev)

    # Return the average loss across time steps
    return temporal_loss / (num_time_steps - 1)

def dice_score(pred, target, smooth=1e-6):
    """
    Calculate the Dice score between predicted and target tensors.

    Args:
    pred (torch.Tensor): Predicted tensor. Expected to be probabilities (e.g., after a sigmoid or softmax layer).
    target (torch.Tensor): Ground truth tensor. Expected to be binary (0s and 1s).
    smooth (float): Smoothing factor to avoid division by zero.

    Returns:
    float: Dice score.
    """
    #print("dice score function")
    #print("Shape of pred", pred.shape)
    #print("Shape of ground truth", target.shape)

    #pred = pred.detach().cpu().numpy()
    #target = target.detach().cpu().numpy()
    #explore_3D_array_comparison(pred[0, :, :, :], target[0, :, :, :])
    
    pred_flat = pred.reshape(-1)
    target_flat = target.reshape(-1)
    
    intersection = (pred_flat * target_flat).sum()
    dice = (2. * intersection + smooth) / (pred_flat.sum() + target_flat.sum() + smooth)
    
    return dice

def dice_coefficient_binary(pred, target, smooth=1e-8):
    intersection = torch.sum(pred * target)
    dice = (2. * intersection + smooth) / (torch.sum(pred) + torch.sum(target) + smooth)
    return dice

def dice_loss_binary(pred, target):
    #print("dice loss binary function")
    #print("Shape of pred", pred.shape)
    #print("Shape of ground truth", target.shape)
    dice = dice_coefficient_binary(pred, target)
    return 1.0 - dice

def DiceScoreTemporalLabelled(preds, targets, epsilon=1e-6):
    """
    Compute the Dice score between the predictions and targets.

    Args:
    preds: Predicted segmentation, assumed to be in shape (batch_size, timepoint, 1, 112, 88, 88)
    targets: Ground truth segmentation, same shape as preds.
    epsilon: Small value to avoid division by zero.

    Returns:
    dice: Dice score averaged first over timepoints and then over batch.
    """
    #print("During Dice Score")
    #print("Shape of all_predictions", preds.shape)
    #print("Shape of ground truth", targets.shape)
    #explore_3D_array_comparison(preds.detach().cpu().numpy()[0, 0, :, :, :], targets.detach().cpu().numpy()[0, 0, :, :, :])
    

    # Flatten predictions and targets to calculate intersection and sums
    preds = preds.view(preds.size(0), preds.size(1), -1)  # Shape: (batch_size, timepoints, -1)
    targets = targets.view(targets.size(0), targets.size(1), -1)  # Shape: (batch_size, timepoints, -1)

    # Compute intersection
    intersection = (preds * targets).sum(dim=-1)

    # Compute Dice score per timepoint
    dice_per_timepoint = (2. * intersection + epsilon) / (preds.sum(dim=-1) + targets.sum(dim=-1) + epsilon)

    # First, average Dice score over timepoints for each batch
    dice_per_batch = dice_per_timepoint.mean(dim=1)

    # Then, average over batch
    dice = dice_per_batch.mean()

    return dice

def DiceLossTemporalLabelled(preds, targets):
    """
    Compute the Dice loss based on the Dice score.
    
    Returns:
    loss: Dice loss averaged first over timepoints and then over batch.
    """
    return 1 - dice_score(preds, targets)


def BCELossTemporalLabelled(preds, targets):
    """
    Compute the Binary Cross-Entropy loss averaged over time points and batches.

    Args:
    preds (torch.Tensor): Predicted logits with shape (batch_size, time_points, H, W, D)
    targets (torch.Tensor): Ground truth with the same shape as preds

    Returns:
    torch.Tensor: Average BCE loss over all time points and batches
    """
    
    #print("During BCE Loss")
    #print("Shape of all_predictions", preds.shape)
    #print("Shape of ground truth", targets.shape)

    # Initialize the loss function
    criterion = nn.BCEWithLogitsLoss(reduction='none')
    #criterion = nn.BCEWithLogitsLoss()

    # Calculate the BCE loss for each voxel and time point
    loss = criterion(preds, targets)  # Shape: (batch_size, time_points, H, W, D)
    #print(loss)
    #print("loss", loss.shape)
    
    # Average over the time points
    loss_per_batch_time_avg = loss.mean(dim=1)  # Shape: (batch_size, H, W, D)

    # Average over the batch
    loss_avg = loss_per_batch_time_avg.mean()  # Scalar value

    return loss_avg

def weighted_dice_loss(output, target, class_weights, smooth=1e-8):
    num_classes = output.shape[2]  # C (number of classes)
    #print("num classes in function:", num_classes)
    dice_losses = []
    
    for c in range(num_classes):
        pred_class = output[:, 0, c, :, :, :]  # Extract class `c` predictions
        target_class = target[:, 0, c, :, :, :]  # Extract class `c` ground truth
        
        intersection = torch.sum(pred_class * target_class)
        dice = (2. * intersection + smooth) / (torch.sum(pred_class) + torch.sum(target_class) + smooth)
        
        dice_losses.append(1.0 - dice)  # Convert Dice score to Dice loss
    
    dice_losses = torch.stack(dice_losses)  # Shape: (num_classes,)

    # **Fix: Ensure class_weights is on the same device**
    class_weights = class_weights.to(dice_losses.device)

    # Apply class weights
    weighted_loss = torch.sum(class_weights * dice_losses) / torch.sum(class_weights)
    
    return weighted_loss


def SCC_loss(output_logits, all_f, targets):

    #print("In SSC loss function")
    
    #print("Shape of all_pred-logits", output_logits.shape)
    #print("Shape of ground truth", targets.shape)
    #print("Uniques in ground truth", torch.unique(targets))
    #print("Shape of all_f", all_f.shape)
    
    num_classes = 3  # Adjust based on your actual number of classes
    
    #### getting the cross entropy loss
    ##########################################
    #the_bce_loss0 = BCELossTemporalLabelled((output_logits[:, :, 0, :, :, :]).float(), (targets[:, :, 0, :, :, :]).float())
    #the_bce_loss1 = BCELossTemporalLabelled((output_logits[:, :, 1, :, :, :]).float(), (targets[:, :, 1, :, :, :]).float())
    #the_bce_loss2 = BCELossTemporalLabelled((output_logits[:, :, 2, :, :, :]).float(), (targets[:, :, 2, :, :, :]).float())
    #normalized_bce_loss = the_bce_loss0 + the_bce_loss1 + the_bce_loss2
    #normalized_bce_loss = normalized_bce_loss / num_classes 
    normalized_bce_loss = torch.tensor(0.0)
    #print("BCE loss", the_bce_loss0.item(), the_bce_loss1.item(), the_bce_loss2.item())

    output = F.softmax(output_logits, dim=2) # softmax should be done across the class dimension
    #print("Shape of all_pred-after softmax", output.shape)
    #print("Uniques in preds", torch.unique(output))
    #### getting the dice scores
    ##############################################################################
    
    #explore_3D_array_comparison_three(output.detach().cpu().numpy()[0, 0, 0, :, :, :], output.detach().cpu().numpy()[0, 0, 1, :, :, :], output.detach().cpu().numpy()[0, 0, 2, :, :, :])
    #explore_3D_array_comparison_three(targets.detach().cpu().numpy()[0, 0, 0, :, :, :], targets.detach().cpu().numpy()[0, 0, 1, :, :, :], targets.detach().cpu().numpy()[0, 0, 2, :, :, :])
    #explore_3D_array_overlay_GT(targets.detach().cpu().numpy()[0, 0, 1, :, :, :], output.detach().cpu().numpy()[0, 0, 1, :, :, :])
    #explore_3D_array_overlay_GT(targets.detach().cpu().numpy()[0, 0, 2, :, :, :], output.detach().cpu().numpy()[0, 0, 2, :, :, :])
    
    #dice0 = DiceScoreTemporalLabelled((output[:, :, 0, :, :, :]).float(), (targets[:, :, 0, :, :, :]).float())
    #dice1 = DiceScoreTemporalLabelled((output[:, :, 1, :, :, :]).float(), (targets[:, :, 1, :, :, :]).float())
    #dice2 = DiceScoreTemporalLabelled((output[:, :, 2, :, :, :]).float(), (targets[:, :, 2, :, :, :]).float())
    dice0 = dice_score((output[:, 0, 0, :, :, :]).float(), (targets[:, 0, 0, :, :, :]).float())
    #dice1 = torch.tensor(0.0)
    dice1 = dice_score((output[:, 0, 1, :, :, :]).float(), (targets[:, 0, 1, :, :, :]).float())
    dice2 = dice_score((output[:, 0, 2, :, :, :]).float(), (targets[:, 0, 2, :, :, :]).float())
    print("Dice Score:", dice0.item()*100, dice1.item()*100, dice2.item()*100)
    
    #### getting the dice loss
    #########################################################################################
    #loss0 = DiceLossTemporalLabelled((output[:, :, 0, :, :, :]).float(), (targets[:, :, 0, :, :, :]).float())
    #loss1 = DiceLossTemporalLabelled((output[:, :, 1, :, :, :]).float(), (targets[:, :, 1, :, :, :]).float())
    #loss2 = DiceLossTemporalLabelled((output[:, :, 2, :, :, :]).float(), (targets[:, :, 2, :, :, :]).float())
    loss0 = dice_loss_binary((output[:, 0, 0, :, :, :]).float(), (targets[:, 0, 0, :, :, :]).float())
    loss1 = dice_loss_binary((output[:, 0, 1, :, :, :]).float(), (targets[:, 0, 1, :, :, :]).float())
    #loss1 = torch.tensor(0.0)
    loss2 = dice_loss_binary((output[:, 0, 2, :, :, :]).float(), (targets[:, 0, 2, :, :, :]).float())
    print("Dice Loss:", loss0.item(), loss1.item(), loss2.item())
    
    # Total loss is the sum of losses for all classes
    #normalized_dice_loss = (0.1*loss0) + loss1 + loss2 
    normalized_dice_loss = (0.1*loss0) + loss1 + (1.2*loss2) 
    normalized_dice_loss = normalized_dice_loss / (0.1+1+1.2) # Normalize the total loss by the number of classes
    
    #class_weights = torch.tensor([0.1, 1.0, 1.0])#.to(device)  # Adjust weights based on class importance
    #normalized_dice_loss = weighted_dice_loss(output.float(), targets.float(), class_weights)
    
    #### getting the high level feature consistency loss
    #########################################################################################
    #hlfc = TemporalHLFCLoss(all_f)
    hlfc = torch.tensor(0.0)
    #print("hlfc loss: ", hlfc.item())
    
    final_loss = normalized_dice_loss #+ normalized_bce_loss 
    #(0.45*normalized_dice_loss) + (0.45*normalized_bce_loss) + (0.1*hlfc)
    
    #fields=['dice', 'BCE', 'hlfc', 'loss1', 'smoothness loss', 'loss2', 'total_loss']
    all_of_them = [normalized_dice_loss.item(), normalized_bce_loss.item(), hlfc.item(), final_loss.item()]
    
    return final_loss, dice1, dice2, all_of_them
    

def get_other_demographics(id_list):

    all_ages_batch = []
    all_ICV_batch = []
    all_diagnosis_batch = []
    
    for cur_ID in id_list:
        
        # Filter rows where ID matches
        filtered_df = demographics[demographics['ID'].isin(cur_ID)]
        sorted_df = filtered_df.sort_values(by='Age', ascending=True)
        sorted_df["Diagnosis"] = sorted_df["Diagnosis"].replace(mapping).fillna(-1)
        
        #print(filtered_df)
        #print(sorted_df.shape)
        #print(sorted_df)
        #print("\n\n ------------ \n\n")
        
        all_ages = sorted_df['Age'].to_numpy()
        all_ICV = sorted_df['ICV'].to_numpy()
        all_diagnosis = sorted_df['Diagnosis'].to_numpy()

        for time in range(sorted_df.shape[0], max_tp, 1):
            #print("time value", time)
            all_ages = np.append(all_ages,-1)
            all_ICV = np.append(all_ICV, -1)
            all_diagnosis = np.append(all_diagnosis,-1)

        #print(all_ages)
        #print(all_ICV)
        #print(all_diagnosis)
        #print("\n ----------------------------------------------------- \n ----------------------------------------------------- \n")

        all_ages_batch.append(all_ages)
        all_ICV_batch.append(all_ICV)
        all_diagnosis_batch.append(all_diagnosis)

        #print(all_ages_batch.shape, all_ICV_batch.shape, all_diagnosis_batch.shape)  
        #print(len(all_ages_batch))  
        #print("all_ages_batch", all_ages_batch[0])  
        
    #print("Whole all ages", all_ages_batch)
    #print("\n\n ***************************************************** \n ***************************************************** \n\n")

    all_ages_batch = np.array(all_ages_batch)
    all_ICV_batch = np.array(all_ICV_batch)
    all_diagnosis_batch = np.array(all_diagnosis_batch)

    return all_ages_batch, all_ICV_batch, all_diagnosis_batch



class get_loss(nn.Module):

    def __init__(self):
        super(get_loss, self).__init__()
        
    def forward(self, output_logits, all_f, targets, get_volume, total_tp, ages, all_IDs, cur_fold, loss_name):

        #target[target == 4] = 3 
        if (loss_name=="loss1"):
            #print("enters in loss1 condition")
            #print("prediction size", output_logits.size())
            loss_1, dice1, dice2, all_of_them = SCC_loss(output_logits, all_f, targets)
            final_loss = loss_1
            #print("in loss1 type:", type(final_loss))
            #print("loss 1 ---", final_loss)
            del output_logits, all_f
            clear_gpu_memory()

        if(loss_name=="loss2"):
            #print("enters in loss2 condition")
            #print(get_volume)
            #get_volume = (get_volume/2097152)
            #get_volume = torch.tensor(get_volume, dtype=torch.float32).cuda()
            #loss_2 = smoothness(get_volume, total_tp)
            """
            loss_2_1 = smoothness_updated(get_volume, total_tp, ages, 1)
            loss_2_2 = smoothness_updated(get_volume, total_tp, ages, 2)
            final_loss = (loss_2_1 + loss_2_2) / 2
            """
            dice1 = dice2 = torch.tensor(0.0)
            final_loss = torch.tensor(0.0, requires_grad=True)
            #print("loss 2 ---", final_loss)
            #all_of_them = [-1, -1, -1, -1, loss_2.item(), final_loss.item()]
            all_of_them = final_loss.item()
            #del get_volume
            clear_gpu_memory()

        if(loss_name=="loss3"):
            #print("enters in loss3 condition")
            #loss_3 = age_constraint(get_volume, total_tp, ages)
            dice1 = dice2 = torch.tensor(0.0)
            #final_loss = loss_3
            final_loss = torch.tensor(0.0, requires_grad=True)
            #print("loss 3 ---", final_loss)
            all_of_them = final_loss.item()

        if(loss_name == "vol_loss"):

            #print(all_IDs)
            #ages, ICVs, diagnosis = get_other_demographics(all_IDs)
            #loss_4 = vol_loss_calculate(get_volume, total_tp.numpy(), ages, ICVs, diagnosis, cur_fold)
            #loss_4 = vol_loss_calculate_old(get_volume, total_tp.numpy(), ages, ICVs, diagnosis, cur_fold)
            dice1 = dice2 = torch.tensor(0.0)
            loss_4 = torch.tensor(0.0, requires_grad=True)
            final_loss = loss_4
            #print("loss 4 ---", final_loss)
            all_of_them = loss_4.item()

        #print(all_of_them)
        #fields=['Dice', 'BCE', 'hlfc', 'loss1', 'Smoothness Loss OR loss2', 'Age Contraint Loss OR loss3', 'Mean Avg Volume loss', 'Total Loss']
        return final_loss, dice1.data, dice2.data, all_of_them

