"""
STMA-HP-SNN: Robust Hybrid Plasticity Spiking Neural Network with Multi-scale Biological Dynamics
Task: 35-class Speech Command Recognition on Google Speech Commands (GSC v0.2)
"""

from __future__ import print_function
import os
import sys
import torch
import torch.nn as nn
import torchaudio
import torchaudio.transforms as T
from torchaudio.datasets import SPEECHCOMMANDS
import numpy as np
import time
import argparse
from pre_syn_model import SNN_Model
from shared_parameters import *
import torchaudio.functional as F_audio

# =================  Command-Line Argument Parsing =================
parser = argparse.ArgumentParser()
parser.add_argument('--data_path', type=str, default='./data/speech_commands')
parser.add_argument('--save_path', type=str, default='./checkpoints/speech_35class')
parser.add_argument('--num_classes', type=int, default=35)
# parser.add_argument('--num_epochs', type=int, default=50)
parser.add_argument('--seed', type=int, default=7)
opt = parser.parse_args()


num_classes = opt.num_classes
# num_epochs = opt.num_epochs
cfg_fc[1] = num_classes

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# =================  Random Seed Configuration for Reproducibility =================
def setup_seed(seed):
    import random
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


setup_seed(opt.seed)

SELECTED_CLASSES = [
    'backward', 'bed', 'bird', 'cat', 'dog', 'down', 'eight', 'five', 
    'follow', 'forward', 'four', 'go', 'happy', 'house', 'learn', 
    'left', 'marvin', 'nine', 'no', 'off', 'on', 'one', 'right', 
    'seven', 'sheila', 'six', 'stop', 'three', 'tree', 'two', 
    'up', 'visual', 'wow', 'yes', 'zero'
]

# =================  Dataset Definition & Spatiotemporal Feature Extraction (120-D) =================
class SpeechCommands35Class(torch.utils.data.Dataset):
    """
        Google Speech Commands v0.2 Full 35-class Dataset Loader.
        Spatiotemporal Feature Engineering:
          - 40-D Static MFCCs
          - 40-D First-order differentials (Delta / Velocity)
          - 40-D Second-order differentials (Delta-Delta / Acceleration)
          Concatenated into a 120-dimensional spatiotemporal representation vector.
    """

    def __init__(self, root, subset='training', sample_rate=16000, duration=1.0):
        self.sample_rate = sample_rate
        self.num_samples = int(sample_rate * duration)
        self.selected_classes = SELECTED_CLASSES
        self.class_to_idx = {cls: i for i, cls in enumerate(self.selected_classes)}
        self.subset = subset

        # Load official data split (training, validation, or testing)
        full_dataset = SPEECHCOMMANDS(root, download=True, subset=subset)


        self.samples = []
        for item in full_dataset:
            label = item[2]
            if label in self.selected_classes:
                self.samples.append(item)

        print(f"Loaded {len(self.samples)} samples for subset '{subset}'")
        print(f"Classes: {self.selected_classes}")

        # Static acoustic feature extractor: 40 Mel frequency channels
        self.mfcc_transform = T.MFCC(
            sample_rate=sample_rate,
            n_mfcc=40,
            melkwargs={
                'n_fft': 400,
                'hop_length': 160,
                'n_mels': 40,
                'center': False
            }
        )
        # SpecAugment data augmentation (applied to training set only)
        self.freq_mask = T.FrequencyMasking(freq_mask_param=3)
        self.time_mask = T.TimeMasking(time_mask_param=8)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        waveform, sample_rate, label, speaker_id, utterance_number = self.samples[idx]

        if waveform.size(1) < self.num_samples:
            pad = torch.zeros(1, self.num_samples - waveform.size(1))
            waveform = torch.cat([waveform, pad], dim=1)
        else:
            waveform = waveform[:, :self.num_samples]

        if self.subset == 'training':
            shift = np.random.randint(-800, 800)
            waveform = torch.roll(waveform, shifts=shift, dims=1)
        mfcc = self.mfcc_transform(waveform)
        delta1 = F_audio.compute_deltas(mfcc)
        delta2 = F_audio.compute_deltas(delta1)
        combined_feat = torch.cat([mfcc, delta1, delta2], dim=1)

        if self.subset == 'training':
            combined_feat = self.freq_mask(combined_feat)
            combined_feat = self.time_mask(combined_feat)

        mfcc = combined_feat.squeeze(0).transpose(0, 1)

        mean = mfcc.mean(dim=0, keepdim=True)
        std = mfcc.std(dim=0, keepdim=True) + 1e-8
        mfcc = (mfcc - mean) / std
        curr_frames = mfcc.size(0)
        if curr_frames < time_window:
            pad = torch.zeros(time_window - curr_frames, mfcc.size(1))
            mfcc = torch.cat([mfcc, pad], dim=0)
        else:
            mfcc = mfcc[:time_window, :]
        label_idx = self.class_to_idx[label]
        return mfcc, label_idx

# =================  Training Epoch Function (Two-Timescale Alternating Optimization) =================
def train_epoch(model, train_loader, optim_base, optim_local, criterion, epoch):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    start_time = time.time()

    for batch_idx, (inputs, targets) in enumerate(train_loader):
        inputs = inputs.to(device)  # [batch, time, input_dim]
        targets = targets.to(device)

        outputs = model(inputs)
        loss = criterion(outputs, targets)

        for i_update in range(num_updates):
            optim_base.zero_grad()
            loss.backward()
            optim_base.step()

        optim_local.step()
        optim_local.zero_grad()

        total_loss += loss.item()

        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    epoch_time = time.time() - start_time
    avg_loss = total_loss / len(train_loader)
    avg_acc = 100. * correct / total

    return avg_loss, avg_acc, epoch_time


def val(model, val_loader, criterion):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            total_loss += loss.item()

            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    avg_loss = total_loss / len(val_loader)
    avg_acc = 100. * correct / total

    return avg_loss, avg_acc

# =================  Main Training Routine & Model Checkpoint Selection =================
def main():
    os.makedirs(opt.save_path, exist_ok=True)

    print("Loading training data...")
    train_dataset = SpeechCommands35Class(opt.data_path, subset='training')
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True
    )
    print("Loading Val data...")
    val_dataset = SpeechCommands35Class(opt.data_path, subset='validation')
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True
    )
    print("Loading Test data...")
    test_dataset = SpeechCommands35Class(opt.data_path, subset='testing')
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True
    )
    print(f"\nDataset Statistics:")
    print(f"  Training samples: {len(train_dataset)}")
    print(f"  Val samples: {len(val_dataset)}")
    print(f"  Test samples: {len(test_dataset)}")
    print(f"  Input features: {num_mfcc}")
    print(f"  Time window: {time_window}")
    print(f"  Output classes: {num_classes}")

    model = SNN_Model(input_features=120)
    model.to(device)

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

    best_acc = 0.0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

    print(f"\n{'=' * 60}")
    print(f"Starting Training for {num_epochs} epochs")
    print(f"{'=' * 60}")

    for epoch in range(num_epochs):
        print(f"Epoch {epoch + 1}/{num_epochs}")

        train_loss, train_acc, epoch_time = train_epoch(
            model, train_loader, optim_base, optim_local, criterion, epoch
        )
        print(f"alpha1={model.alpha1.item():.4f}, alpha2={model.alpha2.item():.4f}")

        val_loss, val_acc = val(model, val_loader, criterion)

        scheduler_base.step()
        scheduler_local.step()

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        print(f"  Time: {epoch_time:.2f}s")

        if val_acc > best_acc:
            best_acc = val_acc

            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optim_base_state_dict': optim_base.state_dict(),
                'optim_local_state_dict': optim_local.state_dict(),
                'best_acc': best_acc,
                'history': history
            }, 'best_model.pth')
            print(f"  New best model! Acc: {best_acc:.2f}%")

    print(f"\n{'=' * 60}")
    print(f"Training Complete!")
    print(f"Best Val Accuracy: {best_acc:.2f}%")
    print(f"{'=' * 60}")

    np.save('./history.npy', history)

    best_checkpoint = torch.load('best_model.pth')
    if 'model_state_dict' in best_checkpoint:
        model.load_state_dict(best_checkpoint['model_state_dict'])
    else:
        model.load_state_dict(best_checkpoint)
    test_loss, test_acc = val(model, test_loader, criterion)
    print(f"Final Test Accuracy: {test_acc:.2f}%")

    return history


if __name__ == "__main__":
    history = main()