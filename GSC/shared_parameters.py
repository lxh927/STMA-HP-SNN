"""
Shared Hyperparameters and Configurations for Google Speech Commands (GSC v0.2)
"""

# ========== Spiking Neuron & Plasticity Parameters ==========
thresh = 0.35          # Baseline firing threshold
lens = 0.5             # Surrogate gradient rectangular window width
decay = 0.95           # Membrane potential retention factor
w_decay = 0.95         # Local Hebbian plasticity trace retention factor

# ========== Network Topology ==========
cfg_fc = [1024, 35]     # [1024 hidden neurons, 35 output keyword classes]


# ========== Optimization & Training Settings ==========
batch_size = 500       # Mini-batch size for training and evaluation
num_epochs = 30        # Total training epochs
num_updates = 1

# ========== Temporal Simulation Settings ==========
time_window = 100       #  Total simulation timesteps
tau_w = 100            #  Nominal synaptic time constant parameter

# ========== Decoupled Two-Timescale Learning Rates ==========
gp_learning_rate = 0.01    # Primary learning rate for synaptic weights
lp_learning_rate = 0.001    # Decoupled learning rate for biological meta-parameters

# ========== Acoustic Front-End Configurations ==========
sample_rate = 16000    #  Audio sampling frequency
duration = 1.0         # Utterance duration in seconds
num_mfcc = 40          # Base Mel-Frequency Cepstral Coefficients