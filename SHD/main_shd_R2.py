"""
STMA-HP-SNN: Robust Hybrid Plasticity Spiking Neural Network with Multi-scale Biological Dynamics
Task: 20-class Spoken Digit Recognition on Spiking Heidelberg Digits (SHD)
Paper: "An Enhanced Hybrid Plasticity Spiking Neural Network with Multi-scale Biological Dynamics for Speech Command Recognition"
Validation Protocol: 9:1 internal train/validation split for checkpoint selection;
Optimization: Two-Timescale Alternating First-Order Optimization Framework
"""
import os
import torch
import torch.nn as nn
import numpy as np
import h5py
import time
from torch.utils.data import Dataset, DataLoader, Subset
from pre_syn_model import SNN_Model, setup_seed
from shared_parameters import *

# ========== Command-Line Arguments & Environment Setup ==========
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
num_classes = 20
input_dim = 350
save_dir = './checkpoints/shd_experiment'
os.makedirs(save_dir, exist_ok=True)

setup_seed(42)

# ========== Neuromorphic Dataset & Spatiotemporal Feature Engineering ==========
class SHDDataset(Dataset):
    def __init__(self, file_path, input_dim=input_dim, time_steps=time_window, subset='training'):
        self.file_path = file_path
        self.input_dim = input_dim
        self.time_steps = time_steps
        self.subset = subset

        with h5py.File(file_path, 'r') as f:
            self.labels = np.array(f['labels'], dtype=np.int64)
            self.num_samples = len(self.labels)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        with h5py.File(self.file_path, 'r') as f:
            times = np.array(f['spikes/times'][idx])
            units = np.array(f['spikes/units'][idx])
        # Apply spatiotemporal data augmentation exclusively to the training subset
        if self.subset == 'training' and len(times) > 0:
            stretch_factor = np.random.uniform(0.9, 1.1)
            times = times * stretch_factor

            shift_amount = np.random.uniform(-0.05, 0.05)
            times = times + shift_amount

            units = units.astype(np.int32)
            unit_shift = np.random.randint(-10, 11)
            units = np.clip(units + unit_shift, 0, 699)

            mask = (times >= 0) & (times < 1.0)
            times = times[mask]
            units = units[mask]

        spike_tensor = torch.zeros((self.time_steps, self.input_dim))

        if len(times) > 0:
            # Temporal discretization: [0, 1s] -> [0, T-1]
            t_bins = (times * self.time_steps).astype(np.int64)
            t_bins = np.clip(t_bins, 0, self.time_steps - 1)
            # Spatial downsampling: 700 channels -> 350 channels
            u_bins = (units // 2).astype(np.int64)
            u_bins = np.clip(u_bins, 0, self.input_dim - 1)

            spike_tensor[t_bins, u_bins] = 1.0

        spike_shift = torch.cat([torch.zeros((1, self.input_dim)), spike_tensor[:-1, :]], dim=0)
        onset = (spike_tensor - spike_shift).clamp(min=0)
        offset = (spike_shift - spike_tensor).clamp(min=0)
        combined_feat = torch.cat([spike_tensor, onset, offset], dim=1)

        return combined_feat, self.labels[idx]


# ========== Training & Evaluation Functions ==========
def train_epoch(model, train_loader, optim_base, optim_local, criterion, epoch):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    start_time = time.time()

    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        # --- Phase 1: Fast Synaptic Weight Update via BPTT ---
        for i_update in range(num_updates):
            optim_base.zero_grad()
            loss.backward()
            optim_base.step()
        # --- Phase 2: Slow Biological Meta-Parameter Adaptation---
        optim_local.step()
        optim_local.zero_grad()

        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    return total_loss / len(train_loader), 100. * correct / total, time.time() - start_time


def test_epoch(model, test_loader, criterion):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    return total_loss / len(test_loader), 100. * correct / total


# ========== Main Routine: 9:1 Split, Training & Blind Evaluation ==========
def main():
    train_path = './data/shd_train.h5'
    test_path = './data/shd_test.h5'

    full_train = SHDDataset(train_path, subset='training')
    full_val = SHDDataset(train_path, subset='val')
    split = int(0.1 * len(full_train))

    train_loader = DataLoader(Subset(full_train, range(split, len(full_train))), batch_size=batch_size, shuffle=True,
                              num_workers=4)
    val_loader = DataLoader(Subset(full_val, range(split)), batch_size=batch_size, shuffle=False, num_workers=4)
    test_loader = DataLoader(SHDDataset(test_path, subset='test'), batch_size=batch_size, shuffle=False, num_workers=4)

    model = SNN_Model(input_features=input_dim * 3).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel Parameters:")
    print(f"  Total: {total_params:,}")
    print(f"  Trainable: {trainable_params:,}")

    param_base, param_local = model.parameter_split()
    optim_base = torch.optim.Adam(param_base, lr=gp_learning_rate, weight_decay=1e-4)
    optim_local = torch.optim.Adam(param_local, lr=lp_learning_rate, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    scheduler_base = torch.optim.lr_scheduler.CosineAnnealingLR(optim_base, T_max=num_epochs)
    scheduler_local = torch.optim.lr_scheduler.CosineAnnealingLR(optim_local, T_max=num_epochs)

    history = {
        'train_loss': [], 'train_acc': [],
        'test_loss': [], 'test_acc': []
    }
    best_acc = 0.0
    converge_epoch = 0

    print(f"Starting Training...")
    for epoch in range(num_epochs):
        tr_loss, tr_acc, duration = train_epoch(model, train_loader, optim_base, optim_local, criterion, epoch)

        val_loss, val_acc = test_epoch(model, val_loader, criterion)

        scheduler_base.step()
        scheduler_local.step()

        history['train_loss'].append(tr_loss)
        history['train_acc'].append(tr_acc)
        history['test_loss'].append(val_loss)
        history['test_acc'].append(val_acc)

        print(f"Epoch [{epoch + 1}/{num_epochs}] "
              f"Train Loss: {tr_loss:.4f} Acc: {tr_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}% | Time: {duration:.1f}s")

        if val_acc > best_acc:
            best_acc = val_acc
            converge_epoch = epoch + 1
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optim_base_state_dict': optim_base.state_dict(),
                'optim_local_state_dict': optim_local.state_dict(),
                'best_acc': best_acc,
                'history': history
            }, 'best_model.pth')
            print(f" >>> Best Model Saved at Epoch {converge_epoch}! Val Acc: {best_acc:.2f}%")

    np.save('./history.npy', history)


    print("\n" + "=" * 60)
    best_ckpt = torch.load('best_model.pth')
    model.load_state_dict(best_ckpt['model_state_dict'])
    test_loss, final_test_acc = test_epoch(model, test_loader, criterion)
    print(f">>> [FINAL BLIND TEST] Test Acc: {final_test_acc:.2f}% (Selected at Epoch {converge_epoch})")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()