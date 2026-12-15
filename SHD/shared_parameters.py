"""
Shared Hyperparameters and Configurations for SHD
"""

# ========== Spiking Neuron & Plasticity Parameters ==========
thresh = 0.5          # Baseline firing threshold
lens = 0.5             # Surrogate gradient rectangular window width
decay = 0.90           # Membrane potential retention factor
w_decay = 0.95         # Local Hebbian plasticity trace retention factor

# ========== Network Topology  ==========
cfg_fc = [1024, 20]     # [1024 hidden neurons, 20 output keyword classes]

# ========== Optimization & Training Settings ==========
batch_size = 256      # # Mini-batch size for training and evaluation
num_epochs = 30
num_updates = 1

# ========== Temporal Simulation Settings ==========
time_window = 100       # Total simulation timesteps
tau_w = 100            # Nominal synaptic time constant parameter

# ========== Decoupled Two-Timescale Learning Rates ==========
gp_learning_rate = 0.01
lp_learning_rate = 0.001

